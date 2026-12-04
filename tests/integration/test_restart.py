"""A restart in the middle of a run, on a real SQLite file.

Life 1 starts a run, finishes ``fetch`` and dies while ``stats`` is running. Life 2 is a
new process: a new clock whose *monotonic* origin starts again from zero, an hour of
wall time later. The run must finish, and every time in the database must be on the
wall scale and consistent across the two lives.
"""

from __future__ import annotations

import asyncio
import contextlib
from collections.abc import AsyncIterator, Callable
from pathlib import Path

import pytest

from taskflow.core.events import PipelineFinished
from taskflow.handlers.registry import validation_context
from taskflow.models import RunStatus as S
from taskflow.storage.sql import SqlStorage, sqlite_url
from tests.coordinator_env import Env, make_env
from tests.factories import define
from tests.fakes import FakeClock

WALL_1 = 1_800_000_000.0
DOWNTIME = 3600.0
# Monotonic readings in these tests stay far below this; a stored value under it
# would be a monotonic time leaking into the database.
WALL_FLOOR = WALL_1 - 1


async def until(condition: Callable[[], bool]) -> None:
    """Wait for ``condition`` with real sleeps: aiosqlite answers from its own thread,
    so yielding to the event loop a fixed number of times is not enough."""
    async with asyncio.timeout(5):
        while not condition():  # noqa: ASYNC110 - no event to wait on; a test helper
            await asyncio.sleep(0.001)


def running(env: Env, task_id: str) -> Callable[[], bool]:
    return lambda: any(key[1] == task_id for key in env.runner.running)


def finished(env: Env, run_id: int) -> Callable[[], bool]:
    # The event, not "no longer active": it is published after the final save.
    return lambda: any(
        isinstance(e, PipelineFinished) and e.pipeline_run_id == run_id for e in env.events
    )


@pytest.fixture
def db_path(tmp_path: Path) -> Path:
    return tmp_path / "taskflow.db"


@contextlib.asynccontextmanager
async def life(db_path: Path, clock: FakeClock) -> AsyncIterator[Env]:
    async with SqlStorage(sqlite_url(db_path), validation_context=validation_context()) as storage:
        env = make_env(repo=storage, tasks_repo=storage, clock=clock)
        try:
            yield env
        finally:
            await env.coordinator.aclose()  # a crash, as far as storage can tell


async def test_run_interrupted_by_a_restart_finishes_with_correct_times(db_path: Path) -> None:
    async with life(db_path, FakeClock(t=500.0, wall_offset=WALL_1 - 500.0)) as first:
        for task in [
            define("fetch", root=True),
            define("stats", ["fetch"]),
            define("report", ["stats"]),
        ]:
            await first.coordinator.add_task(task)
        record = await first.coordinator.start_pipeline("fetch")
        await until(running(first, "fetch"))
        await first.clock.advance(5)
        first.runner.succeed("fetch")
        await until(running(first, "stats"))
        await first.clock.advance(5)
        assert await first.statuses(record.id) == {"fetch": S.SUCCESS, "stats": S.RUNNING}
        died_at = first.clock.wall()

    async with life(db_path, FakeClock(t=0.0, wall_offset=died_at + DOWNTIME)) as second:
        restarted_at = second.clock.wall()
        await second.coordinator.recover()
        await until(running(second, "stats"))
        [job] = second.runner.started
        assert (job.task_id, job.attempt) == ("stats", 2)
        await second.clock.advance(7)
        second.runner.succeed("stats")
        await until(running(second, "report"))
        second.runner.succeed("report")
        await until(finished(second, record.id))

        pipeline = await second.repo.get_pipeline_run(record.id)
        runs = {r.task_id: r for r in await second.repo.pipeline_task_runs(record.id)}

    assert pipeline is not None
    assert pipeline.status is S.SUCCESS
    assert pipeline.started_at == record.started_at == WALL_1  # untouched by the restart
    assert pipeline.finished_at is not None
    assert pipeline.finished_at >= restarted_at
    assert {r.status for r in runs.values()} == {S.SUCCESS}

    fetch, stats, report = runs["fetch"], runs["stats"], runs["report"]
    assert fetch.finished_at is not None
    assert fetch.finished_at < died_at < restarted_at
    assert stats.started_at == restarted_at  # the new attempt, on the new wall clock
    assert stats.finished_at == restarted_at + 7
    assert stats.attempt == 2
    assert stats.error is None
    assert stats.duration_sec == 1.0  # measured by the runner, not wall subtraction
    stored_moments = [
        moment
        for run in runs.values()
        for moment in (run.scheduled_at, run.started_at, run.finished_at)
    ]
    assert all(m is not None and m > WALL_FLOOR for m in stored_moments)
    assert report.started_at is not None
    assert report.started_at >= stats.finished_at


async def test_tasks_survive_a_restart(db_path: Path) -> None:
    async with life(db_path, FakeClock()) as first:
        await first.coordinator.add_task(define("fetch", root=True))
        await first.coordinator.add_task(define("stats", ["fetch"]))

    async with life(db_path, FakeClock()) as second:
        await second.coordinator.recover()
        assert [t.id for t in second.registry.all()] == ["fetch", "stats"]
        assert second.coordinator.next_tick_at("fetch") is not None
