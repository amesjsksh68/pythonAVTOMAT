"""Startup recovery: rebuilding runs that a dead process left behind in storage.

Each test writes the state a crashed process would leave (directly through the
repositories) and checks what ``Coordinator.recover`` makes of it.
"""

from __future__ import annotations

from typing import Any

import pytest

from taskflow.core.coordinator import INTERRUPTED
from taskflow.core.errors import PipelineAlreadyRunning
from taskflow.core.events import PipelineFinished
from taskflow.models import PipelineRun, RunStatus, TaskDefinition, TaskRun
from taskflow.models import RunStatus as S
from taskflow.storage.memory import InMemoryRunRepository, InMemoryTaskRepository
from tests.coordinator_env import Env, make_env, settle
from tests.factories import define


class DeadProcess:
    """Storage as a crashed process left it."""

    def __init__(self) -> None:
        self.repo = InMemoryRunRepository()
        self.tasks = InMemoryTaskRepository()

    async def store(self, *definitions: TaskDefinition) -> None:
        for definition in definitions:
            await self.tasks.save_task(definition, created_at=1.0)

    async def pipeline(self, root: str, root_status: RunStatus, attempt: int = 1) -> PipelineRun:
        record, root_run = await self.repo.create_pipeline_run(
            root_task=root, started_at=1.0, deadline_at=None
        )
        await self.repo.save_task_run(root_run.model_copy(update=_fields(root_status, attempt)))
        return record

    async def task_run(
        self, pipeline_run_id: int, task_id: str, status: RunStatus, attempt: int = 1
    ) -> TaskRun:
        run = await self.repo.create_task_run(
            pipeline_run_id=pipeline_run_id, task_id=task_id, status=S.PENDING, scheduled_at=1.0
        )
        run = run.model_copy(update=_fields(status, attempt))
        await self.repo.save_task_run(run)
        return run

    async def restart(self) -> Env:
        env = make_env(repo=self.repo, tasks_repo=self.tasks)
        await env.coordinator.recover()
        await settle()
        return env


def _fields(status: RunStatus, attempt: int) -> dict[str, Any]:
    if status is S.PENDING:
        return {}
    return {"status": status, "attempt": attempt, "started_at": 1.0}


def chain(**fields: Any) -> list[TaskDefinition]:
    """fetch -> stats -> report."""
    return [
        define("fetch", root=True, **fields),
        define("stats", ["fetch"], **fields),
        define("report", ["stats"], **fields),
    ]


async def test_definitions_are_loaded_whatever_their_order_and_roots_tick() -> None:
    dead = DeadProcess()
    # Stored in id order: "report" and "stats" come before the "fetch" they depend on.
    await dead.store(*chain())

    env = await dead.restart()

    assert [t.id for t in env.registry.all()] == ["fetch", "report", "stats"]
    assert env.coordinator.next_tick_at("fetch") is not None
    assert env.coordinator.next_tick_at("stats") is None


async def test_interrupted_attempt_with_attempts_left_runs_again() -> None:
    dead = DeadProcess()
    await dead.store(*chain())
    record = await dead.pipeline("fetch", S.RUNNING, attempt=1)

    env = await dead.restart()

    [job] = env.runner.started
    assert (job.task_id, job.attempt) == ("fetch", 2)
    for task in ["fetch", "stats", "report"]:
        env.runner.succeed(task)
        await settle()
    assert await env.pipeline_status(record.id) is S.SUCCESS


async def test_interrupted_last_attempt_fails_and_skips_descendants() -> None:
    dead = DeadProcess()
    await dead.store(*chain(retry={"max_attempts": 1}))
    record = await dead.pipeline("fetch", S.RUNNING, attempt=1)

    env = await dead.restart()

    assert env.runner.started == []
    assert await env.statuses(record.id) == {
        "fetch": S.FAILED,
        "stats": S.SKIPPED,
        "report": S.SKIPPED,
    }
    [fetch] = await env.repo.list_task_runs(task_id="fetch")
    assert fetch.error == INTERRUPTED
    assert fetch.finished_at == env.clock.wall()
    assert await env.pipeline_status(record.id) is S.FAILED
    assert [e.status for e in env.events if isinstance(e, PipelineFinished)] == [S.FAILED]


async def test_success_whose_child_was_never_created_carries_on() -> None:
    # The process saved fetch=SUCCESS and died before creating the run of stats.
    dead = DeadProcess()
    await dead.store(*chain())
    record = await dead.pipeline("fetch", S.SUCCESS)

    env = await dead.restart()

    assert env.runner.started_tasks() == ["stats"]
    assert await env.statuses(record.id) == {"fetch": S.SUCCESS, "stats": S.RUNNING}


async def test_failure_whose_descendants_were_never_skipped_is_completed() -> None:
    dead = DeadProcess()
    await dead.store(*chain())
    record = await dead.pipeline("fetch", S.FAILED)

    env = await dead.restart()

    assert await env.statuses(record.id) == {
        "fetch": S.FAILED,
        "stats": S.SKIPPED,
        "report": S.SKIPPED,
    }
    assert await env.pipeline_status(record.id) is S.FAILED


@pytest.mark.parametrize("status", [S.PENDING, S.RETRYING])
async def test_waiting_tasks_go_straight_to_the_queue(status: RunStatus) -> None:
    dead = DeadProcess()
    await dead.store(*chain())
    record = await dead.pipeline("fetch", S.SUCCESS)
    await dead.task_run(record.id, "stats", status)

    env = await dead.restart()

    assert env.runner.started_tasks() == ["stats"]


async def test_run_that_was_being_cancelled_ends_cancelled() -> None:
    # Cancelled while stats was running: report got CANCELLED, stats stayed RUNNING.
    dead = DeadProcess()
    await dead.store(*chain())
    record = await dead.pipeline("fetch", S.SUCCESS)
    await dead.task_run(record.id, "stats", S.RUNNING)
    await dead.task_run(record.id, "report", S.CANCELLED, attempt=0)

    env = await dead.restart()

    assert env.runner.started == []  # a cancelled run never retries
    assert await env.statuses(record.id) == {
        "fetch": S.SUCCESS,
        "stats": S.FAILED,
        "report": S.CANCELLED,
    }
    assert await env.pipeline_status(record.id) is S.CANCELLED


async def test_run_whose_pipeline_was_deleted_is_abandoned() -> None:
    dead = DeadProcess()  # no definitions stored any more
    record = await dead.pipeline("fetch", S.RUNNING)
    await dead.task_run(record.id, "stats", S.PENDING)

    env = await dead.restart()

    assert await env.statuses(record.id) == {"fetch": S.FAILED, "stats": S.CANCELLED}
    assert await env.pipeline_status(record.id) is S.CANCELLED
    assert env.coordinator.active_pipeline(record.id) is None


async def test_resumed_run_counts_against_max_active_runs() -> None:
    dead = DeadProcess()
    await dead.store(*chain())
    await dead.pipeline("fetch", S.RUNNING)

    env = await dead.restart()

    with pytest.raises(PipelineAlreadyRunning):
        await env.coordinator.start_pipeline("fetch")
