"""Coordinator + real Executor + real handlers: a diamond end to end.

The coordinator unit tests use ``FakeRunner``; this one checks the real pieces fit:
``Job`` built from the definition, handler params validated, events on the bus, and a
flaky task retried through the Scheduler until it succeeds.
"""

from __future__ import annotations

import asyncio
import random
from typing import Any

from pydantic import BaseModel

from taskflow.core.coordinator import Coordinator
from taskflow.core.errors import TransientError
from taskflow.core.events import Event, EventBus, PipelineFinished, RunFailed, RunSucceeded
from taskflow.core.executor import Executor
from taskflow.core.registry import TaskRegistry
from taskflow.core.scheduler import Scheduler
from taskflow.handlers.registry import HandlerSpec, handler, validation_context
from taskflow.models import RunStatus, TaskDefinition
from taskflow.storage.memory import InMemoryRunRepository, InMemoryTaskRepository
from tests.fakes import FakeClock


class StepParams(BaseModel):
    name: str
    fail_times: int = 0


def make_handlers(log: list[str]) -> dict[str, HandlerSpec[Any]]:
    handlers: dict[str, HandlerSpec[Any]] = {}
    failures: dict[str, int] = {}

    @handler("step", StepParams, registry=handlers)
    async def step(params: StepParams) -> None:
        await asyncio.sleep(0)
        if failures.get(params.name, 0) < params.fail_times:
            failures[params.name] = failures.get(params.name, 0) + 1
            raise TransientError(f"{params.name} not yet")
        log.append(params.name)

    return handlers


def task(
    handlers: dict[str, HandlerSpec[Any]], task_id: str, deps: list[str], **extra: Any
) -> TaskDefinition:
    data: dict[str, Any] = {
        "id": task_id,
        "handler": "step",
        "params": {"name": task_id, **extra},
        "depends_on": deps,
        "retry": {"max_attempts": 3, "base_delay": 1.0, "max_delay": 1.0},
    }
    if not deps:
        data["schedule"] = {"kind": "interval", "value": "3600"}
    return TaskDefinition.model_validate(data, context=validation_context(handlers))


async def test_diamond_with_a_flaky_branch_completes() -> None:
    log: list[str] = []
    handlers = make_handlers(log)
    clock = FakeClock()
    bus = EventBus()
    events: list[Event] = []
    bus.subscribe(Event, events.append)
    registry = TaskRegistry()
    for definition in [
        task(handlers, "fetch", []),
        task(handlers, "stats", ["fetch"], fail_times=1),
        task(handlers, "report", ["fetch"]),
        task(handlers, "summary", ["stats", "report"]),
    ]:
        registry.add(definition)
    repo = InMemoryRunRepository()
    coordinator: Coordinator

    async def on_due(key: str) -> None:
        await coordinator.on_due(key)

    scheduler = Scheduler(clock, on_due)
    coordinator = Coordinator(
        registry=registry,
        repo=repo,
        tasks=InMemoryTaskRepository(),
        runner=Executor(handlers, bus, clock),
        timer=scheduler,
        bus=bus,
        clock=clock,
        rng=random.Random(1),
    )
    loop = asyncio.create_task(scheduler.run())
    try:
        record = await coordinator.start_pipeline("fetch")
        for _ in range(5):  # each step lets attempts finish and retries come due
            await clock.advance(1.0)
    finally:
        loop.cancel()
        await asyncio.gather(loop, return_exceptions=True)

    assert log[0] == "fetch"
    assert log[-1] == "summary"
    assert sorted(log) == ["fetch", "report", "stats", "summary"]
    runs = {r.task_id: r for r in await repo.pipeline_task_runs(record.id)}
    assert {t: r.status for t, r in runs.items()} == dict.fromkeys(runs, RunStatus.SUCCESS)
    assert runs["stats"].attempt == 2
    assert [e.task_id for e in events if isinstance(e, RunFailed)] == ["stats"]
    assert len([e for e in events if isinstance(e, RunSucceeded)]) == 4
    [finished] = [e for e in events if isinstance(e, PipelineFinished)]
    assert finished.status is RunStatus.SUCCESS
