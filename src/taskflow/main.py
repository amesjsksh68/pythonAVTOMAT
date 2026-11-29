"""Composition root: the only place that knows every concrete class.

The core depends on ports (``Clock``, ``RunRepository``, ``TaskRepository``); here they
get their real implementations, and the core gets wired to the API. Run with::

    uv run uvicorn --factory taskflow.main:create_app
"""

from __future__ import annotations

import logging
import random
from typing import Any

from fastapi import FastAPI

from taskflow.api.app import Core, Lifecycle
from taskflow.api.app import create_app as create_api
from taskflow.config import Settings
from taskflow.core.clock import RealClock
from taskflow.core.coordinator import Coordinator
from taskflow.core.events import EventBus
from taskflow.core.executor import Executor
from taskflow.core.forecast.estimator import DurationEstimator
from taskflow.core.forecast.forecaster import Forecaster
from taskflow.core.forecast.montecarlo import MonteCarloEngine
from taskflow.core.policies import Lcpf, Priority, fifo
from taskflow.core.ports import Clock, Notifier, RunRepository, TaskRepository
from taskflow.core.registry import TaskRegistry
from taskflow.core.scheduler import Scheduler
from taskflow.handlers import builtin  # noqa: F401  (registers built-in handlers)
from taskflow.handlers.registry import HANDLERS, HandlerSpec, validation_context
from taskflow.notify.alerts import Alerts
from taskflow.notify.console import ConsoleNotifier
from taskflow.notify.telegram import TelegramNotifier
from taskflow.storage.sqlite import SqliteStorage


def build_core(
    settings: Settings | None = None,
    *,
    clock: Clock | None = None,
    repo: RunRepository | None = None,
    tasks: TaskRepository | None = None,
    notifier: Notifier | None = None,
    handlers: dict[str, HandlerSpec[Any]] | None = None,
) -> Core:
    """Assemble the core. Every argument has a production default; tests override.

    Without ``repo`` and ``tasks`` both live in one ``SqliteStorage`` at
    ``settings.db_path``; it is opened and closed by the app's lifespan.
    """
    settings = settings or Settings()
    clock = clock or RealClock()
    handlers = HANDLERS if handlers is None else handlers
    resources: list[Lifecycle] = []
    if repo is None or tasks is None:
        storage = SqliteStorage(settings.db_path, validation_context=validation_context(handlers))
        resources.append(storage)
        repo, tasks = repo or storage, tasks or storage
    bus = EventBus()
    # Started after storage and stopped before it (resources stop in reverse order).
    alerts = Alerts(notifier or make_notifier(settings))
    alerts.subscribe(bus)
    resources.append(alerts)
    registry = TaskRegistry()

    # Scheduler and coordinator need each other: the scheduler calls the coordinator
    # back, the coordinator books keys on the scheduler. The closure breaks the cycle:
    # it looks ``coordinator`` up only when a key is due, long after both exist.
    coordinator: Coordinator

    async def on_due(key: str) -> None:
        await coordinator.on_due(key)

    scheduler = Scheduler(clock, on_due)
    # One policy object for the dispatcher and the forecast simulator (rule 3.2.6).
    priority: Priority = Lcpf() if settings.policy == "lcpf" else fifo
    coordinator = Coordinator(
        registry=registry,
        repo=repo,
        tasks=tasks,
        runner=Executor(handlers, bus, clock),
        timer=scheduler,
        bus=bus,
        clock=clock,
        rng=random.Random(settings.retry_seed),
        priority=priority,
        max_concurrent=settings.max_concurrent,
        max_active_runs=settings.max_active_runs,
    )

    estimator = DurationEstimator(
        default_strategy=settings.forecast_strategy,  # type: ignore[arg-type]
        alpha=settings.forecast_ewma_alpha,
    )

    def _get_pipeline_spec(run_id: int) -> object:
        state = coordinator.active_pipeline(run_id)
        return state.spec if state is not None else None

    def _get_pipeline_deadline(run_id: int) -> float | None:
        state = coordinator.active_pipeline(run_id)
        return state.record.deadline_at if state is not None else None

    forecaster = Forecaster(
        estimator=estimator,
        repo=repo,
        clock=clock,
        workers=settings.max_concurrent,
        priority=priority,
        get_pipeline_spec=_get_pipeline_spec,  # type: ignore[arg-type]
        get_pipeline_deadline=_get_pipeline_deadline,
        remaining_k=settings.forecast_remaining_k,
        recovered_margin_sec=settings.forecast_recovered_margin_sec,
        renotify_delta_sec=settings.forecast_renotify_delta_sec,
        recheck_interval_sec=settings.forecast_recheck_interval_sec,
        overrun_factor=settings.forecast_overrun_factor,
        mc_engine=(
            MonteCarloEngine(rng=random.Random(), n_trials=settings.forecast_mc_trials)
            if settings.forecast_mc_trials > 0
            else None
        ),
        # The forecaster owns the duration estimates, so it keeps lcpf's levels fresh.
        on_bottom_levels=priority.update if isinstance(priority, Lcpf) else None,
    )
    forecaster.subscribe(bus)
    # After ``alerts``: resources stop in reverse, so the re-check loop stops first and
    # an SLA alert it publishes on the way out still reaches the alert queue.
    resources.append(forecaster)

    return Core(
        registry=registry,
        coordinator=coordinator,
        scheduler=scheduler,
        repo=repo,
        forecaster=forecaster,
        validation_context=validation_context(handlers),
        resources=tuple(resources),
    )


def make_notifier(settings: Settings) -> Notifier:
    """Telegram when a token is configured, the console otherwise (PLAN.md 5.12)."""
    if settings.tg_token is None or settings.tg_chat_id is None:
        return ConsoleNotifier()
    return TelegramNotifier(settings.tg_token.get_secret_value(), settings.tg_chat_id)


def create_app() -> FastAPI:
    """Factory for uvicorn (``--factory``): settings are read at startup, not import."""
    # httpx logs every request URL at INFO, and Telegram URLs contain the bot token.
    logging.getLogger("httpx").setLevel(logging.WARNING)
    return create_api(build_core())
