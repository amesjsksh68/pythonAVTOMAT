"""Executor: runs one attempt of a task — *how*, never *whether to retry*.

It limits parallelism, enforces the timeout, classifies the outcome and publishes
``RunStarted`` then ``RunSucceeded`` / ``RunFailed(retryable)``. Deciding whether a
failed run gets another attempt is the coordinator's job (it knows the retry policy
and the attempts left), so the executor stays a pure "do it once" component.
"""

from __future__ import annotations

import asyncio
import logging
from collections.abc import Awaitable, Callable, Mapping
from dataclasses import dataclass
from typing import Any

from taskflow.core.errors import PermanentError, TransientError
from taskflow.core.events import EventBus, RunFailed, RunStarted, RunSucceeded
from taskflow.core.ports import Clock

logger = logging.getLogger(__name__)

DEFAULT_MAX_CONCURRENT = 4

Handler = Callable[..., Awaitable[object]]
"""``await handler(**params)``. The core never imports the handler registry: the
mapping name -> handler is injected, and ``HandlerSpec`` fits this shape."""

Outcome = RunSucceeded | RunFailed


@dataclass(frozen=True, slots=True, kw_only=True)
class Job:
    """Everything needed to run one attempt.

    Flat values rather than a ``TaskDefinition``: the executor needs five fields of
    it, and keeping it this narrow lets it run anything (retries, workers later)
    without knowing about schedules or dependencies.
    """

    run_id: int
    pipeline_run_id: int
    task_id: str
    attempt: int
    handler: str
    params: Mapping[str, Any]
    timeout: float


class Executor:
    """Runs jobs with at most ``max_concurrent`` handlers active at once.

    Error classification:

    ============================  ==========  ===================================
    raised by the handler         retryable   why
    ============================  ==========  ===================================
    ``TransientError``            yes         the handler says another try helps
    ``PermanentError``            no          the handler says it cannot help
    ``TimeoutError`` / timeout    yes         a slow dependency is usually temporary
    unknown handler name          no          the same name will be unknown again
    any other ``Exception``       yes         unclassified; logged with traceback
    ============================  ==========  ===================================

    Cancellation (``CancelledError``) is not a failure: it propagates and no outcome
    is published — the coordinator that cancelled the run records it.

    The timeout covers only the handler, not the wait for a free slot: otherwise a
    busy executor would time out jobs that never got to run. And a timeout cannot stop
    code that ``asyncio.to_thread`` already handed to a thread: the coroutine is
    abandoned, but the thread runs on to completion.
    """

    def __init__(
        self,
        handlers: Mapping[str, Handler],
        bus: EventBus,
        clock: Clock,
        *,
        max_concurrent: int = DEFAULT_MAX_CONCURRENT,
    ) -> None:
        if max_concurrent < 1:
            raise ValueError(f"max_concurrent must be >= 1, got {max_concurrent}")
        self._handlers = handlers
        self._bus = bus
        self._clock = clock
        self._semaphore = asyncio.Semaphore(max_concurrent)
        self._running = 0
        # Same reason as in Scheduler: the loop holds tasks weakly.
        self._in_flight: set[asyncio.Task[Outcome]] = set()

    @property
    def running(self) -> int:
        """Handlers executing right now (holding a slot)."""
        return self._running

    @property
    def in_flight(self) -> int:
        """Jobs passed to ``submit`` and not finished, waiting for a slot included."""
        return len(self._in_flight)

    def submit(self, job: Job) -> asyncio.Task[Outcome]:
        """Run ``job`` in the background; the outcome arrives as an event.

        The task is also returned, for callers (and tests) that want to await it.
        """
        task = asyncio.create_task(self.execute(job), name=f"run:{job.run_id}#{job.attempt}")
        self._in_flight.add(task)
        task.add_done_callback(self._on_task_done)
        return task

    async def execute(self, job: Job) -> Outcome:
        """Wait for a slot, run the handler, publish and return the outcome."""
        async with self._semaphore:
            # Published only after a slot is taken: "started" means the handler is
            # really running, so the forecaster measures run time, not queue time.
            started_at = self._clock.now()
            await self._bus.publish(
                RunStarted(**_ids(job), started_at=started_at),
            )
            logger.info("run started", extra=_log_fields(job))
            self._running += 1
            try:
                outcome = await self._run_handler(job, started_at)
            finally:
                self._running -= 1
        # Outside the semaphore: the next job starts while subscribers (coordinator,
        # storage) react to this outcome.
        await self._bus.publish(outcome)
        return outcome

    async def _run_handler(self, job: Job, started_at: float) -> Outcome:
        try:
            handler = self._handlers.get(job.handler)
            if handler is None:
                raise PermanentError(f"unknown handler {job.handler!r}")
            await asyncio.wait_for(handler(**job.params), job.timeout)
        except TimeoutError as exc:
            # wait_for's own TimeoutError has no message; one raised by the handler
            # may. Both are retryable.
            error = str(exc) or f"timed out after {job.timeout:g}s"
            return self._failed(job, started_at, f"TimeoutError: {error}", retryable=True)
        except TransientError as exc:
            return self._failed(job, started_at, _describe(exc), retryable=True)
        except PermanentError as exc:
            return self._failed(job, started_at, _describe(exc), retryable=False)
        except Exception as exc:
            # Exception, not BaseException: CancelledError must propagate.
            logger.exception("handler raised an unclassified error", extra=_log_fields(job))
            return self._failed(job, started_at, _describe(exc), retryable=True)

        logger.info("run succeeded", extra=_log_fields(job))
        return RunSucceeded(**_ids(job), started_at=started_at, finished_at=self._clock.now())

    def _failed(self, job: Job, started_at: float, error: str, *, retryable: bool) -> RunFailed:
        logger.warning("run failed: %s", error, extra={**_log_fields(job), "retryable": retryable})
        return RunFailed(
            **_ids(job),
            started_at=started_at,
            finished_at=self._clock.now(),
            error=error,
            retryable=retryable,
        )

    def _on_task_done(self, task: asyncio.Task[Outcome]) -> None:
        self._in_flight.discard(task)
        if task.cancelled():
            return
        exc = task.exception()
        if exc is not None:
            logger.error("executor task crashed: %s", task.get_name(), exc_info=exc)


def _ids(job: Job) -> dict[str, Any]:
    return {
        "run_id": job.run_id,
        "pipeline_run_id": job.pipeline_run_id,
        "task_id": job.task_id,
        "attempt": job.attempt,
    }


def _log_fields(job: Job) -> dict[str, Any]:
    return {"task_id": job.task_id, "run_id": job.run_id, "attempt": job.attempt}


def _describe(exc: BaseException) -> str:
    return f"{type(exc).__name__}: {exc}"
