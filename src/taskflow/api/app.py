"""FastAPI application: lifespan, error mapping, health.

The API is a thin adapter. Routes parse input, call the core and shape output; every
refusal of the core is a ``TaskflowError`` that ``_core_error`` turns into an HTTP
code here, in one table, so routes stay a few lines long and the codes are consistent.
"""

from __future__ import annotations

import asyncio
import contextlib
import logging
from collections.abc import AsyncIterator, Mapping
from dataclasses import dataclass
from typing import Annotated, Protocol

from fastapi import Depends, FastAPI, Request
from fastapi.responses import JSONResponse
from pydantic import ValidationError

from taskflow.core import errors
from taskflow.core.coordinator import Coordinator
from taskflow.core.forecast.forecaster import Forecaster
from taskflow.core.ports import RunRepository
from taskflow.core.registry import TaskRegistry
from taskflow.core.scheduler import Scheduler

logger = logging.getLogger(__name__)

STATUS_BY_ERROR: dict[type[errors.TaskflowError], int] = {
    errors.TaskNotFound: 404,
    errors.PipelineNotFound: 404,
    errors.TaskAlreadyExists: 409,
    errors.TaskHasDependents: 409,
    errors.PipelineAlreadyRunning: 409,
    errors.PipelineAlreadyFinished: 409,
    errors.NotARoot: 409,
    errors.CycleError: 422,
    errors.UnknownDependency: 422,
    errors.PipelineRuleViolation: 422,
}
"""Anything not listed (``InvalidTransition``) is a bug in the core, hence 500."""


class Lifecycle(Protocol):
    """Something the app opens on startup and closes on shutdown (the database)."""

    async def start(self) -> None: ...

    async def stop(self) -> None: ...


@dataclass(frozen=True, slots=True)
class Core:
    """The assembled core the routes work with (built in ``main.py``)."""

    registry: TaskRegistry
    coordinator: Coordinator
    scheduler: Scheduler
    repo: RunRepository
    forecaster: Forecaster
    validation_context: Mapping[str, object]
    """Context for ``TaskDefinition.model_validate`` (the handler registry)."""
    resources: tuple[Lifecycle, ...] = ()
    """Started in order before the core recovers, stopped in reverse after it stops."""


def get_core(request: Request) -> Core:
    core: Core = request.app.state.core
    return core


CoreDep = Annotated[Core, Depends(get_core)]


def create_app(core: Core) -> FastAPI:
    # Imported here: the route modules import CoreDep from this module.
    from taskflow.api import routes_dag, routes_runs, routes_tasks

    app = FastAPI(title="Taskflow", lifespan=_lifespan)
    app.state.core = core
    app.state.loop_task = None
    app.add_exception_handler(errors.TaskflowError, _core_error)  # type: ignore[arg-type]
    app.add_exception_handler(ValidationError, _validation_error)  # type: ignore[arg-type]
    app.include_router(routes_tasks.router)
    app.include_router(routes_runs.router)
    app.include_router(routes_dag.router)

    @app.get("/health")
    async def health(request: Request) -> JSONResponse:
        loop_task: asyncio.Task[None] | None = request.app.state.loop_task
        alive = loop_task is not None and not loop_task.done()
        return JSONResponse(
            {"status": "ok" if alive else "down"}, status_code=200 if alive else 503
        )

    return app


@contextlib.asynccontextmanager
async def _lifespan(app: FastAPI) -> AsyncIterator[None]:
    """Startup sequence (PLAN.md 5.10), then serve, then stop in reverse order.

    Open resources -> recover (tasks, unfinished runs, ticks) -> start the scheduler
    loop -> serve requests. The API accepts requests only after recovery, so nobody
    sees a half-restored registry. On shutdown running attempts are cancelled; they
    stay RUNNING in storage and the next start's recovery deals with them.
    """
    core: Core = app.state.core
    async with contextlib.AsyncExitStack() as stack:
        for resource in core.resources:
            await resource.start()
            stack.push_async_callback(resource.stop)
        await core.forecaster.warm_up()
        await core.coordinator.recover()
        loop_task = asyncio.create_task(core.scheduler.run(), name="scheduler")
        loop_task.add_done_callback(_log_loop_exit)
        app.state.loop_task = loop_task
        stack.push_async_callback(_stop_core, core, loop_task)
        yield


async def _stop_core(core: Core, loop_task: asyncio.Task[None]) -> None:
    loop_task.cancel()
    with contextlib.suppress(asyncio.CancelledError):
        await loop_task
    await core.coordinator.aclose()


def _log_loop_exit(task: asyncio.Task[None]) -> None:
    if not task.cancelled() and task.exception() is not None:
        logger.error("scheduler loop died", exc_info=task.exception())


async def _core_error(request: Request, exc: errors.TaskflowError) -> JSONResponse:
    status = STATUS_BY_ERROR.get(type(exc), 500)
    body = {"error": exc.code, "message": str(exc), **exc.details()}
    return JSONResponse(body, status_code=status)


async def _validation_error(request: Request, exc: ValidationError) -> JSONResponse:
    # A body validated by hand in a route (TaskDefinition needs the handler registry
    # in its context, which FastAPI's own body parsing cannot pass).
    return JSONResponse(
        {
            "error": "validation",
            "message": f"{exc.error_count()} validation error(s)",
            "detail": exc.errors(include_url=False, include_context=False, include_input=False),
        },
        status_code=422,
    )
