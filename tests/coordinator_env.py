"""A coordinator wired to fakes, shared by the coordinator tests."""

from __future__ import annotations

import asyncio
import contextlib
import random
from collections.abc import AsyncIterator
from dataclasses import dataclass, field
from typing import Any

from taskflow.core.coordinator import Coordinator
from taskflow.core.events import Event, EventBus
from taskflow.core.policies import Priority, fifo
from taskflow.core.ports import RunRepository, TaskRepository
from taskflow.core.registry import TaskRegistry
from taskflow.core.scheduler import Scheduler
from taskflow.models import RunStatus, TaskDefinition
from taskflow.storage.memory import InMemoryRunRepository, InMemoryTaskRepository
from tests.factories import define
from tests.fakes import FakeClock, FakeRunner

NO_RETRY = {"max_attempts": 1}
SEED = 42


@dataclass
class Env:
    registry: TaskRegistry
    repo: RunRepository
    tasks: TaskRepository
    runner: FakeRunner
    clock: FakeClock
    scheduler: Scheduler
    coordinator: Coordinator
    events: list[Event] = field(default_factory=list)

    async def statuses(self, pipeline_run_id: int) -> dict[str, RunStatus]:
        return {r.task_id: r.status for r in await self.repo.pipeline_task_runs(pipeline_run_id)}

    async def pipeline_status(self, pipeline_run_id: int) -> RunStatus:
        record = await self.repo.get_pipeline_run(pipeline_run_id)
        assert record is not None
        return record.status

    def assert_work_conserving(self) -> None:
        c = self.coordinator
        assert c.busy <= c.max_concurrent
        assert not (c.busy < c.max_concurrent and c.ready_count > 0), "free slot next to ready task"

    @contextlib.asynccontextmanager
    async def scheduler_running(self) -> AsyncIterator[None]:
        """Run the scheduler loop (needed for retries and ticks) for the block."""
        loop = asyncio.create_task(self.scheduler.run())
        try:
            yield
        finally:
            loop.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await loop


def make_env(
    *tasks: TaskDefinition,
    max_concurrent: int = 4,
    max_active_runs: int = 1,
    repo: RunRepository | None = None,
    tasks_repo: TaskRepository | None = None,
    clock: FakeClock | None = None,
    priority: Priority = fifo,
) -> Env:
    """A coordinator on fakes. ``tasks`` go straight into the registry (not stored);
    pass ``repo`` / ``tasks_repo`` / ``clock`` to share them between two "processes"."""
    registry = TaskRegistry()
    for task in tasks:
        registry.add(task)
    clock = clock or FakeClock()
    repo = repo or InMemoryRunRepository()
    tasks_repo = tasks_repo or InMemoryTaskRepository()
    runner = FakeRunner(clock)
    bus = EventBus()
    coordinator: Coordinator

    async def on_due(key: str) -> None:
        await coordinator.on_due(key)

    scheduler = Scheduler(clock, on_due)
    coordinator = Coordinator(
        registry=registry,
        repo=repo,
        tasks=tasks_repo,
        runner=runner,
        timer=scheduler,
        bus=bus,
        clock=clock,
        rng=random.Random(SEED),
        priority=priority,
        max_concurrent=max_concurrent,
        max_active_runs=max_active_runs,
    )
    env = Env(registry, repo, tasks_repo, runner, clock, scheduler, coordinator)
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
