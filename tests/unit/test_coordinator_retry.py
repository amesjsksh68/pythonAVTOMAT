"""Coordinator retries: booked on the Scheduler, reproducible backoff, no slot held."""

from __future__ import annotations

import random

from taskflow.core.events import RunRetryScheduled
from taskflow.core.retry import backoff_delay
from taskflow.models import RetryPolicy
from taskflow.models import RunStatus as S
from tests.coordinator_env import SEED, diamond, make_env, settle
from tests.factories import define

POLICY = {"max_attempts": 3, "base_delay": 10.0, "max_delay": 100.0}


def expected_delays(count: int) -> list[float]:
    """Delays the coordinator must draw from an RNG seeded like the env's."""
    rng = random.Random(SEED)
    policy = RetryPolicy.model_validate(POLICY)
    return [backoff_delay(policy, n, rng) for n in range(count)]


async def test_retryable_failure_waits_for_backoff_then_runs_again() -> None:
    env = make_env(define("solo", root=True, retry=POLICY))
    [delay] = expected_delays(1)
    async with env.scheduler_running():
        record = await env.coordinator.start_pipeline("solo")
        await settle()
        failed_at = env.clock.wall()
        env.runner.fail("solo", error="TransientError: 503")
        await settle()

        [run] = await env.repo.pipeline_task_runs(record.id)
        assert (run.status, run.attempt, run.error) == (S.RETRYING, 1, "TransientError: 503")
        [event] = [e for e in env.events if isinstance(e, RunRetryScheduled)]
        assert (event.run_id, event.attempt) == (run.id, 2)
        assert event.retry_at == failed_at + delay
        assert env.scheduler.next_run_at(f"retry:{run.id}") == env.clock.now() + delay
        assert env.coordinator.busy == 0  # backoff holds no slot

        await env.clock.advance(delay * 0.99)
        assert len(env.runner.started) == 1  # not yet

        await env.clock.advance(delay * 0.02)
        assert [j.attempt for j in env.runner.started] == [1, 2]
        assert env.runner.started[1].run_id == run.id  # same TaskRun, next attempt

        env.runner.succeed("solo")
        await settle()

    [run] = await env.repo.pipeline_task_runs(record.id)
    assert (run.status, run.attempt, run.error) == (S.SUCCESS, 2, None)
    assert await env.pipeline_status(record.id) is S.SUCCESS


async def test_exhausted_attempts_fail_and_skip_dependents() -> None:
    env = make_env(*diamond(retry=POLICY))
    delays = expected_delays(2)
    async with env.scheduler_running():
        record = await env.coordinator.start_pipeline("ta")
        await settle()
        for delay in delays:
            env.runner.fail("ta")
            await settle()
            await env.clock.advance(delay)
        env.runner.fail("ta")
        await settle()

    assert [j.attempt for j in env.runner.started] == [1, 2, 3]
    statuses = await env.statuses(record.id)
    assert statuses == {"ta": S.FAILED, "tb": S.SKIPPED, "tc": S.SKIPPED, "td": S.SKIPPED}
    retries = [e.attempt for e in env.events if isinstance(e, RunRetryScheduled)]
    assert retries == [2, 3]


async def test_non_retryable_failure_is_final_even_with_attempts_left() -> None:
    env = make_env(define("solo", root=True, retry=POLICY))
    record = await env.coordinator.start_pipeline("solo")
    await settle()

    env.runner.fail("solo", retryable=False, error="PermanentError: 404")
    await settle()

    [run] = await env.repo.pipeline_task_runs(record.id)
    assert (run.status, run.attempt) == (S.FAILED, 1)
    assert not any(isinstance(e, RunRetryScheduled) for e in env.events)
    assert len(env.scheduler) == 0


async def test_other_tasks_use_the_slot_during_backoff() -> None:
    env = make_env(
        define("root", root=True),
        define("flaky", ["root"], retry=POLICY),
        define("steady", ["root"]),
        max_concurrent=1,
    )
    [delay] = expected_delays(1)
    async with env.scheduler_running():
        await env.coordinator.start_pipeline("root")
        await settle()
        env.runner.succeed("root")
        await settle()
        env.runner.fail("flaky")
        await settle()

        assert env.runner.started_tasks() == ["root", "flaky", "steady"]
        env.runner.succeed("steady")
        await settle()
        await env.clock.advance(delay)
        env.runner.succeed("flaky")
        await settle()

    assert env.runner.started_tasks() == ["root", "flaky", "steady", "flaky"]
    assert await env.pipeline_status(1) is S.SUCCESS


async def test_unknown_or_stale_keys_are_ignored() -> None:
    env = make_env(define("solo", root=True))

    await env.coordinator.on_due("retry:999")
    await env.coordinator.on_due("something_else")

    assert env.runner.started == []
    assert env.coordinator.ready_count == 0
