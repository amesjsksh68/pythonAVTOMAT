"""Coordinator cancellation: waiting tasks cancelled, running ones finish, run CANCELLED."""

from __future__ import annotations

import pytest

from taskflow.core.errors import PipelineAlreadyFinished, PipelineNotFound
from taskflow.core.events import PipelineFinished
from taskflow.models import RunStatus as S
from tests.coordinator_env import diamond, make_env, settle
from tests.factories import define

POLICY = {"max_attempts": 3, "base_delay": 10.0, "max_delay": 100.0}


async def test_cancel_lets_running_finish_and_cancels_the_rest() -> None:
    env = make_env(*diamond(), max_concurrent=1)
    record = await env.coordinator.start_pipeline("ta")
    await settle()
    env.runner.succeed("ta")
    await settle()
    assert env.runner.running == [(record.id, "tb")]  # tc waits in the queue

    returned = await env.coordinator.cancel_pipeline(record.id)

    assert returned.status is S.RUNNING  # tb is still in flight
    assert await env.statuses(record.id) == {
        "ta": S.SUCCESS,
        "tb": S.RUNNING,
        "tc": S.CANCELLED,
        "td": S.CANCELLED,
    }

    env.runner.succeed("tb")
    await settle()

    assert env.runner.started_tasks() == ["ta", "tb"]  # the stale tc entry was skipped
    assert (await env.statuses(record.id))["tb"] is S.SUCCESS
    assert await env.pipeline_status(record.id) is S.CANCELLED
    finished = [e for e in env.events if isinstance(e, PipelineFinished)]
    assert [e.status for e in finished] == [S.CANCELLED]


async def test_cancel_during_backoff_cancels_the_retry() -> None:
    env = make_env(define("solo", root=True, retry=POLICY))
    async with env.scheduler_running():
        record = await env.coordinator.start_pipeline("solo")
        await settle()
        env.runner.fail("solo", error="TransientError: 503")
        await settle()
        assert len(env.scheduler) == 1

        returned = await env.coordinator.cancel_pipeline(record.id)
        await env.clock.advance(1_000)

    assert returned.status is S.CANCELLED  # nothing was running: over at once
    [run] = await env.repo.pipeline_task_runs(record.id)
    assert (run.status, run.attempt, run.error) == (S.CANCELLED, 1, "TransientError: 503")
    assert len(env.scheduler) == 0
    assert len(env.runner.started) == 1


async def test_failure_after_cancel_is_not_retried() -> None:
    env = make_env(define("solo", root=True, retry=POLICY))
    record = await env.coordinator.start_pipeline("solo")
    await settle()

    await env.coordinator.cancel_pipeline(record.id)
    env.runner.fail("solo")
    await settle()

    [run] = await env.repo.pipeline_task_runs(record.id)
    assert run.status is S.FAILED
    assert len(env.scheduler) == 0
    assert await env.pipeline_status(record.id) is S.CANCELLED


async def test_cancel_is_idempotent_while_finishing() -> None:
    env = make_env(define("solo", root=True))
    record = await env.coordinator.start_pipeline("solo")
    await settle()

    first = await env.coordinator.cancel_pipeline(record.id)
    second = await env.coordinator.cancel_pipeline(record.id)

    assert first == second


async def test_cancel_unknown_or_finished_run() -> None:
    env = make_env(define("solo", root=True))
    record = await env.coordinator.start_pipeline("solo")
    await settle()
    env.runner.succeed("solo")
    await settle()

    with pytest.raises(PipelineNotFound):
        await env.coordinator.cancel_pipeline(999)
    with pytest.raises(PipelineAlreadyFinished) as info:
        await env.coordinator.cancel_pipeline(record.id)
    assert info.value.details() == {"status": "SUCCESS"}


async def test_cancelled_run_frees_its_place_in_the_queue_for_others() -> None:
    env = make_env(define("hold", root=True), define("queued", root=True), max_concurrent=1)
    await env.coordinator.start_pipeline("hold")
    queued = await env.coordinator.start_pipeline("queued")
    await settle()

    returned = await env.coordinator.cancel_pipeline(queued.id)
    env.runner.succeed("hold")
    await settle()

    assert returned.status is S.CANCELLED
    assert env.runner.started_tasks() == ["hold"]
    assert env.coordinator.ready_count == 0
    # The root may start again: the cancelled run no longer counts as active.
    again = await env.coordinator.start_pipeline("queued")
    await settle()
    assert env.runner.running == [(again.id, "queued")]


async def test_cancel_racing_with_an_outcome_of_the_same_run() -> None:
    env = make_env(*diamond())
    record = await env.coordinator.start_pipeline("ta")
    await settle()

    env.runner.succeed("ta")  # its handling and the cancel contend for the run's lock
    await env.coordinator.cancel_pipeline(record.id)
    await settle()

    statuses = await env.statuses(record.id)
    assert statuses["ta"] is S.SUCCESS
    assert {statuses[t] for t in ("tb", "tc", "td")} <= {S.CANCELLED, S.RUNNING}
    for task in ("tb", "tc"):
        if statuses[task] is S.RUNNING:
            env.runner.succeed(task)
    await settle()
    assert await env.pipeline_status(record.id) is S.CANCELLED
    assert sorted(r.task_id for r in await env.repo.pipeline_task_runs(record.id)) == [
        "ta",
        "tb",
        "tc",
        "td",
    ]
