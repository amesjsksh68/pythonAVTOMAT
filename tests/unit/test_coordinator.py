"""Coordinator: pipeline runs through dependency counters, skipping, run isolation and
the dispatcher's guarantees (slot limit, work conservation, FIFO).

Attempts run on ``FakeRunner``: each one finishes exactly when the test calls
``succeed`` / ``fail``, so the order of events is fully controlled.
"""

from __future__ import annotations

import asyncio
import logging
import random
from dataclasses import dataclass, field
from typing import Any

import pytest

from taskflow.core.coordinator import Coordinator
from taskflow.core.errors import NotARoot, PipelineAlreadyRunning, TaskNotFound
from taskflow.core.events import Event, EventBus, PipelineFinished
from taskflow.core.registry import TaskRegistry
from taskflow.models import RunStatus as S
from taskflow.models import TaskDefinition
from taskflow.storage.memory import InMemoryRunRepository
from tests.factories import define
from tests.fakes import FakeClock, FakeRunner

NO_RETRY = {"max_attempts": 1}


@dataclass
class Env:
    registry: TaskRegistry
    repo: InMemoryRunRepository
    runner: FakeRunner
    clock: FakeClock
    coordinator: Coordinator
    events: list[Event] = field(default_factory=list)

    async def statuses(self, pipeline_run_id: int) -> dict[str, S]:
        return {r.task_id: r.status for r in await self.repo.pipeline_task_runs(pipeline_run_id)}

    async def pipeline_status(self, pipeline_run_id: int) -> S:
        record = await self.repo.get_pipeline_run(pipeline_run_id)
        assert record is not None
        return record.status

    def assert_work_conserving(self) -> None:
        c = self.coordinator
        assert c.busy <= c.max_concurrent
        assert not (c.busy < c.max_concurrent and c.ready_count > 0), "free slot next to ready task"


def make_env(*tasks: TaskDefinition, max_concurrent: int = 4, max_active_runs: int = 1) -> Env:
    registry = TaskRegistry()
    for task in tasks:
        registry.add(task)
    clock = FakeClock()
    repo = InMemoryRunRepository()
    runner = FakeRunner(clock)
    bus = EventBus()
    coordinator = Coordinator(
        registry=registry,
        repo=repo,
        runner=runner,
        bus=bus,
        clock=clock,
        max_concurrent=max_concurrent,
        max_active_runs=max_active_runs,
    )
    env = Env(registry, repo, runner, clock, coordinator)
    bus.subscribe(Event, env.events.append)
    return env


def diamond(**fields: Any) -> list[TaskDefinition]:
    """ta -> tb, ta -> tc, tb -> td, tc -> td."""
    return [
        define("ta", root=True, **fields),
        define("tb", ["ta"], **fields),
        define("tc", ["ta"], **fields),
        define("td", ["tb", "tc"], **fields),
    ]


async def settle() -> None:
    for _ in range(30):
        await asyncio.sleep(0)


async def test_single_task_pipeline_succeeds() -> None:
    env = make_env(define("solo", root=True, timeout=7.0, params={"seconds": 2}))

    record = await env.coordinator.start_pipeline("solo")
    await settle()
    [job] = env.runner.started
    assert (job.task_id, job.attempt, job.handler, job.timeout) == ("solo", 1, "sleep", 7.0)
    assert job.params == {"seconds": 2}
    assert await env.statuses(record.id) == {"solo": S.RUNNING}

    env.runner.succeed("solo")
    await settle()

    [run] = await env.repo.pipeline_task_runs(record.id)
    assert (run.status, run.attempt, run.duration_sec) == (S.SUCCESS, 1, 1.0)
    assert run.id == job.run_id
    assert run.started_at is not None
    assert run.finished_at is not None
    stored = await env.repo.get_pipeline_run(record.id)
    assert stored is not None
    assert (stored.status, stored.finished_at) == (S.SUCCESS, env.clock.wall())
    assert env.events == [
        PipelineFinished(
            pipeline_run_id=record.id,
            root_task="solo",
            status=S.SUCCESS,
            finished_at=env.clock.wall(),
        )
    ]
    assert env.coordinator.active_pipeline(record.id) is None


async def test_diamond_runs_join_once_and_only_after_both_parents() -> None:
    env = make_env(*diamond())
    record = await env.coordinator.start_pipeline("ta")
    await settle()
    assert env.runner.started_tasks() == ["ta"]

    env.runner.succeed("ta")
    await settle()
    assert env.runner.running == [(record.id, "tb"), (record.id, "tc")]

    env.runner.succeed("tb")
    await settle()
    assert "td" not in env.runner.started_tasks()  # still waits for tc
    assert await env.statuses(record.id) == {"ta": S.SUCCESS, "tb": S.SUCCESS, "tc": S.RUNNING}

    env.runner.succeed("tc")
    await settle()
    env.runner.succeed("td")
    await settle()

    started = env.runner.started_tasks()
    assert started.count("td") == 1
    assert started.index("td") > max(started.index("tb"), started.index("tc"))
    assert await env.statuses(record.id) == dict.fromkeys(["ta", "tb", "tc", "td"], S.SUCCESS)
    assert await env.pipeline_status(record.id) is S.SUCCESS


async def test_failed_branch_skips_join_while_sibling_finishes() -> None:
    env = make_env(*diamond(retry=NO_RETRY))
    record = await env.coordinator.start_pipeline("ta")
    await settle()
    env.runner.succeed("ta")
    await settle()

    env.runner.fail("tb", error="PermanentError: nope", retryable=False)
    await settle()

    # td is skipped at once; tc is not killed and the run is not over yet.
    assert await env.statuses(record.id) == {
        "ta": S.SUCCESS,
        "tb": S.FAILED,
        "tc": S.RUNNING,
        "td": S.SKIPPED,
    }
    assert await env.pipeline_status(record.id) is S.RUNNING

    env.runner.succeed("tc")
    await settle()

    assert (await env.statuses(record.id))["tc"] is S.SUCCESS
    assert "td" not in env.runner.started_tasks()
    assert await env.pipeline_status(record.id) is S.FAILED
    failed = [r for r in await env.repo.pipeline_task_runs(record.id) if r.task_id == "tb"]
    assert failed[0].error == "PermanentError: nope"


async def test_both_parents_failing_skip_the_join_once() -> None:
    env = make_env(*diamond(retry=NO_RETRY))
    record = await env.coordinator.start_pipeline("ta")
    await settle()
    env.runner.succeed("ta")
    await settle()

    env.runner.fail("tc")
    await settle()
    env.runner.fail("tb")
    await settle()

    runs = await env.repo.pipeline_task_runs(record.id)
    assert [r.task_id for r in runs].count("td") == 1
    assert await env.pipeline_status(record.id) is S.FAILED


async def test_root_failure_skips_everything() -> None:
    env = make_env(*diamond(retry=NO_RETRY))
    record = await env.coordinator.start_pipeline("ta")
    await settle()

    env.runner.fail("ta")
    await settle()

    assert await env.statuses(record.id) == {
        "ta": S.FAILED,
        "tb": S.SKIPPED,
        "tc": S.SKIPPED,
        "td": S.SKIPPED,
    }
    assert await env.pipeline_status(record.id) is S.FAILED
    assert env.runner.started_tasks() == ["ta"]


async def test_independent_branch_keeps_going_after_a_failure() -> None:
    # root -> bad, root -> good -> after_good. One slot: bad runs first and fails.
    env = make_env(
        define("root", root=True),
        define("bad", ["root"], retry=NO_RETRY),
        define("good", ["root"]),
        define("after_good", ["good"]),
        max_concurrent=1,
    )
    record = await env.coordinator.start_pipeline("root")
    await settle()
    env.runner.succeed("root")
    await settle()
    env.runner.fail("bad")
    await settle()
    env.runner.succeed("good")
    await settle()
    env.runner.succeed("after_good")
    await settle()

    assert env.runner.started_tasks() == ["root", "bad", "good", "after_good"]
    assert (await env.statuses(record.id))["after_good"] is S.SUCCESS
    assert await env.pipeline_status(record.id) is S.FAILED


async def test_two_runs_of_one_pipeline_do_not_interfere() -> None:
    env = make_env(*diamond(retry=NO_RETRY), max_active_runs=2)
    first = await env.coordinator.start_pipeline("ta")
    second = await env.coordinator.start_pipeline("ta")
    await settle()
    assert env.runner.running == [(first.id, "ta"), (second.id, "ta")]

    env.runner.succeed("ta", first.id)
    await settle()
    # Only the first run advanced: its own counters, not the second's.
    assert env.runner.running == [(first.id, "tb"), (first.id, "tc"), (second.id, "ta")]

    env.runner.fail("ta", second.id)
    await settle()
    assert await env.pipeline_status(second.id) is S.FAILED
    assert await env.pipeline_status(first.id) is S.RUNNING

    env.runner.succeed("tb", first.id)
    env.runner.succeed("tc", first.id)
    await settle()
    env.runner.succeed("td", first.id)
    await settle()

    assert await env.statuses(first.id) == dict.fromkeys(["ta", "tb", "tc", "td"], S.SUCCESS)
    assert (await env.statuses(second.id))["td"] is S.SKIPPED


async def test_max_active_runs_refuses_another_start_until_finished() -> None:
    env = make_env(define("solo", root=True))
    await env.coordinator.start_pipeline("solo")

    with pytest.raises(PipelineAlreadyRunning):
        await env.coordinator.start_pipeline("solo")

    await settle()
    env.runner.succeed("solo")
    await settle()
    again = await env.coordinator.start_pipeline("solo")
    assert again.id == 2


async def test_simultaneous_starts_cannot_both_pass_the_limit() -> None:
    env = make_env(define("solo", root=True))

    results = await asyncio.gather(
        env.coordinator.start_pipeline("solo"),
        env.coordinator.start_pipeline("solo"),
        return_exceptions=True,
    )

    assert sum(isinstance(r, PipelineAlreadyRunning) for r in results) == 1


async def test_start_refuses_unknown_and_dependent_tasks_without_leaking_a_slot() -> None:
    env = make_env(*diamond())

    with pytest.raises(TaskNotFound):
        await env.coordinator.start_pipeline("zz")
    with pytest.raises(NotARoot):
        await env.coordinator.start_pipeline("tb")

    record = await env.coordinator.start_pipeline("ta")
    assert record.root_task == "ta"


async def test_failed_creation_releases_the_reservation() -> None:
    env = make_env(define("solo", root=True))
    real_create = env.repo.create_pipeline_run
    calls = 0

    async def flaky_create(**kwargs: object) -> object:
        nonlocal calls
        calls += 1
        if calls == 1:
            raise OSError("disk full")
        return await real_create(**kwargs)  # type: ignore[arg-type]

    env.repo.create_pipeline_run = flaky_create  # type: ignore[method-assign,assignment]

    with pytest.raises(OSError, match="disk full"):
        await env.coordinator.start_pipeline("solo")
    assert (await env.coordinator.start_pipeline("solo")).root_task == "solo"


def test_limits_must_be_positive() -> None:
    with pytest.raises(ValueError, match=">= 1"):
        make_env(max_concurrent=0)


# -- dispatcher -------------------------------------------------------------------------


def fan_out(root: str, width: int) -> list[TaskDefinition]:
    return [define(root, root=True)] + [define(f"{root}_{i}", [root]) for i in range(width)]


async def test_slot_limit_and_work_conservation_across_runs() -> None:
    tasks = fan_out("pa", 4) + fan_out("pb", 4) + fan_out("pc", 4)
    env = make_env(*tasks, max_concurrent=2)
    rng = random.Random(7)

    for root in ["pa", "pb", "pc"]:
        await env.coordinator.start_pipeline(root)
        env.assert_work_conserving()
    await settle()

    finished = 0
    while env.runner.running:
        pipeline_run_id, task_id = rng.choice(env.runner.running)
        env.runner.succeed(task_id, pipeline_run_id)
        finished += 1
        await settle()
        env.assert_work_conserving()
        # Once attempts got going, every taken slot is a real running attempt.
        assert env.coordinator.busy == len(env.runner.running)

    assert finished == 15
    assert env.runner.peak == 2
    for pipeline_run_id in (1, 2, 3):
        assert await env.pipeline_status(pipeline_run_id) is S.SUCCESS


async def test_ready_tasks_start_in_readiness_order() -> None:
    names = ["zeta", "alpha", "mid"]
    env = make_env(define("hold", root=True), *(define(n, root=True) for n in names))
    env.coordinator = Coordinator(
        registry=env.registry,
        repo=env.repo,
        runner=env.runner,
        bus=EventBus(),
        clock=env.clock,
        max_concurrent=1,
    )
    await env.coordinator.start_pipeline("hold")
    for name in names:  # become ready in this order while the only slot is taken
        await env.coordinator.start_pipeline(name)
    await settle()
    assert env.coordinator.ready_count == 3

    for task in ["hold", *names]:
        env.runner.succeed(task)
        await settle()

    assert env.runner.started_tasks() == ["hold", "zeta", "alpha", "mid"]


async def test_aclose_cancels_attempts_and_frees_slots() -> None:
    env = make_env(*fan_out("pa", 3))
    await env.coordinator.start_pipeline("pa")
    await settle()
    env.runner.succeed("pa")
    await settle()
    assert env.coordinator.busy == 3

    await env.coordinator.aclose()

    assert env.coordinator.busy == 0
    assert env.runner.running == []


async def test_crashing_attempt_is_logged(caplog: pytest.LogCaptureFixture) -> None:
    env = make_env(define("solo", root=True))

    async def broken_save(run: object) -> None:
        raise OSError("db gone")

    env.repo.save_task_run = broken_save  # type: ignore[method-assign]

    with caplog.at_level(logging.ERROR):
        await env.coordinator.start_pipeline("solo")
        await settle()

    assert "attempt task crashed" in caplog.text
    assert env.coordinator.busy == 0
