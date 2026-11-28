"""Composition root: the only place that knows every concrete class.

The core depends on ports (``Clock``, ``RunRepository``); here they get their real
implementations, and the core gets wired to the API. Run with::

    uv run uvicorn --factory taskflow.main:create_app
"""

from __future__ import annotations

import random
from typing import Any

from fastapi import FastAPI

from taskflow.api.app import Core
from taskflow.api.app import create_app as create_api
from taskflow.config import Settings
from taskflow.core.clock import RealClock
from taskflow.core.coordinator import Coordinator
from taskflow.core.events import EventBus
from taskflow.core.executor import Executor
from taskflow.core.ports import Clock, RunRepository, TaskRepository
from taskflow.core.registry import TaskRegistry
from taskflow.core.scheduler import Scheduler
from taskflow.handlers import builtin  # noqa: F401  (registers built-in handlers)
from taskflow.handlers.registry import HANDLERS, HandlerSpec, validation_context
from taskflow.storage.memory import InMemoryRunRepository, InMemoryTaskRepository


def build_core(
    settings: Settings | None = None,
    *,
    clock: Clock | None = None,
    repo: RunRepository | None = None,
    tasks: TaskRepository | None = None,
    handlers: dict[str, HandlerSpec[Any]] | None = None,
) -> Core:
    """Assemble the core. Every argument has a production default; tests override."""
    settings = settings or Settings()
    clock = clock or RealClock()
    repo = repo or InMemoryRunRepository()
    tasks = tasks or InMemoryTaskRepository()
    handlers = HANDLERS if handlers is None else handlers
    bus = EventBus()
    registry = TaskRegistry()

    # Scheduler and coordinator need each other: the scheduler calls the coordinator
    # back, the coordinator books keys on the scheduler. The closure breaks the cycle:
    # it looks ``coordinator`` up only when a key is due, long after both exist.
    coordinator: Coordinator

    async def on_due(key: str) -> None:
        await coordinator.on_due(key)

    scheduler = Scheduler(clock, on_due)
    coordinator = Coordinator(
        registry=registry,
        repo=repo,
        tasks=tasks,
        runner=Executor(handlers, bus, clock),
        timer=scheduler,
        bus=bus,
        clock=clock,
        rng=random.Random(settings.retry_seed),
        max_concurrent=settings.max_concurrent,
        max_active_runs=settings.max_active_runs,
    )
    return Core(
        registry=registry,
        coordinator=coordinator,
        scheduler=scheduler,
        repo=repo,
        validation_context=validation_context(handlers),
    )


def create_app() -> FastAPI:
    """Factory for uvicorn (``--factory``): settings are read at startup, not import."""
    return create_api(build_core())
