"""Ticks after a restart: planned from the last fire; missed ones run only with catchup."""

from __future__ import annotations

from datetime import datetime
from typing import Any

from taskflow.core.coordinator import MAX_CATCHUP
from taskflow.models import RunStatus as S
from taskflow.storage.memory import InMemoryRunRepository, InMemoryTaskRepository
from tests.coordinator_env import Env, make_env, settle
from tests.factories import define
from tests.fakes import FakeClock

W = 1_800_000_000.0  # FakeClock's default wall time at t=0: 2027-01-15T08:00:00Z
EVERY_10S = {"kind": "interval", "value": "10"}


def ts(iso: str) -> float:
    return datetime.fromisoformat(iso).timestamp()


async def restart(
    *,
    last_start: float | None,
    clock: FakeClock | None = None,
    created_at: float = W - 1000,
    **fields: Any,
) -> Env:
    """A root ``tick`` stored at ``created_at`` whose latest (finished) run started at
    ``last_start``; then a new process recovers."""
    repo, tasks = InMemoryRunRepository(), InMemoryTaskRepository()
    await tasks.save_task(
        define("tick", **{"schedule": EVERY_10S, **fields}), created_at=created_at
    )
    if last_start is not None:
        record, root = await repo.create_pipeline_run(
            root_task="tick", started_at=last_start, deadline_at=None
        )
        await repo.save_task_run(root.model_copy(update={"status": S.SKIPPED}))
        await repo.save_pipeline_run(record.model_copy(update={"status": S.SUCCESS}))
    env = make_env(repo=repo, tasks_repo=tasks, clock=clock)
    await env.coordinator.recover()
    await settle()
    return env


async def finish_runs(env: Env, count: int) -> None:
    for _ in range(count):
        env.runner.succeed("tick")
        await settle()


async def test_without_catchup_missed_ticks_are_dropped_and_the_grid_is_kept() -> None:
    env = await restart(last_start=W - 35)

    assert env.runner.started == []
    # The grid of the last fire (W-35 + k*10), not "10 s after the restart".
    assert env.coordinator.next_tick_at("tick") == W + 5


async def test_never_ran_root_keeps_the_grid_of_its_registration() -> None:
    env = await restart(last_start=None, created_at=W - 23)

    assert env.coordinator.next_tick_at("tick") == W + 7


async def test_catchup_runs_missed_ticks_one_after_another() -> None:
    env = await restart(last_start=W - 35, catchup=True)

    assert env.runner.started_tasks() == ["tick"]  # max_active_runs = 1: one at a time
    await finish_runs(env, 2)
    assert env.runner.started_tasks() == ["tick"] * 3  # W-25, W-15, W-5
    await finish_runs(env, 1)

    assert env.runner.started_tasks() == ["tick"] * 3
    assert env.coordinator.next_tick_at("tick") == W + 5


async def test_catchup_is_capped() -> None:
    env = await restart(last_start=W - 1000, catchup=True)  # 100 missed ticks

    await finish_runs(env, MAX_CATCHUP)

    assert len(env.runner.started) == MAX_CATCHUP


async def test_regular_tick_waits_behind_the_catch_up_queue() -> None:
    env = await restart(last_start=W - 25, catchup=True)  # missed: W-15, W-5
    async with env.scheduler_running():
        await env.clock.advance(5)  # the regular W+5 tick fires during catch-up
        assert len(env.runner.started) == 1

        await finish_runs(env, 1)
        assert len(env.runner.started) == 2
        await finish_runs(env, 1)

    assert len(env.runner.started) == 3


async def test_catch_up_run_is_due_by_the_deadline_of_its_own_tick() -> None:
    noon = FakeClock(wall_offset=ts("2027-01-15T12:00:00+00:00"))
    env = await restart(
        last_start=ts("2027-01-14T09:00:00+00:00"),
        clock=noon,
        schedule={"kind": "cron", "value": "0 9 * * *"},
        deadline="09:30",
        catchup=True,
    )

    [state] = [env.coordinator.active_pipeline(job.pipeline_run_id) for job in env.runner.started]
    assert state is not None
    # Due at 09:30 today (already passed), not 09:30 tomorrow.
    assert state.record.deadline_at == ts("2027-01-15T09:30:00+00:00")
    assert state.record.started_at == noon.wall()


async def test_missed_once_runs_only_with_catchup() -> None:
    once = {"kind": "once", "value": "2027-01-15T07:00:00+00:00"}  # an hour before W
    registered = W - 2 * 3600  # before its moment

    skipped = await restart(last_start=None, created_at=registered, schedule=once)
    caught_up = await restart(last_start=None, created_at=registered, schedule=once, catchup=True)
    already_fired = await restart(
        last_start=ts("2027-01-15T07:00:00+00:00"),
        created_at=registered,
        schedule=once,
        catchup=True,
    )

    assert skipped.runner.started == []
    assert skipped.coordinator.next_tick_at("tick") is None
    assert caught_up.runner.started_tasks() == ["tick"]
    assert already_fired.runner.started == []


async def test_disabled_root_does_not_catch_up() -> None:
    env = await restart(last_start=W - 35, catchup=True, enabled=False)

    assert env.runner.started == []
    assert env.coordinator.next_tick_at("tick") is None


async def test_removing_the_root_drops_its_catch_up_queue() -> None:
    env = await restart(last_start=W - 35, catchup=True)

    await env.coordinator.remove_task("tick")  # the active run keeps its snapshot
    await finish_runs(env, 1)

    assert len(env.runner.started) == 1
