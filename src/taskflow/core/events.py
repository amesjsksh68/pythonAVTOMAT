"""Domain events and the in-process EventBus (observer pattern).

The core announces *what happened*; who reacts (coordinator, storage, forecaster,
notifier) is decided by subscriptions made in ``main.py``. The executor therefore
knows nothing about Telegram, and a broken notifier cannot break scheduling.

Moments in events (``*_at``) are wall-clock UTC Unix seconds (``Clock.wall()``):
events are what storage persists, and monotonic values mean nothing after a restart.
Durations are measured separately on the monotonic clock (``Clock.now()``), so a
wall-clock jump during a run cannot distort them.
"""

from __future__ import annotations

import inspect
import logging
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from typing import Any, TypeVar

from taskflow.models import RunStatus

logger = logging.getLogger(__name__)


@dataclass(frozen=True, slots=True, kw_only=True)
class Event:
    """Base class: subscribing to ``Event`` receives everything."""


@dataclass(frozen=True, slots=True, kw_only=True)
class RunEvent(Event):
    """Something happened to one attempt of one task run."""

    run_id: int
    pipeline_run_id: int
    task_id: str
    attempt: int


@dataclass(frozen=True, slots=True, kw_only=True)
class RunStarted(RunEvent):
    started_at: float


@dataclass(frozen=True, slots=True, kw_only=True)
class RunSucceeded(RunEvent):
    started_at: float
    finished_at: float
    duration: float
    """Monotonic seconds. Not ``finished_at - started_at``: the wall clock may have
    jumped in between."""


@dataclass(frozen=True, slots=True, kw_only=True)
class RunFailed(RunEvent):
    """An attempt failed. ``retryable`` is the executor's classification of the error;
    whether a retry actually happens is the coordinator's decision (attempts left)."""

    started_at: float
    finished_at: float
    duration: float
    error: str
    retryable: bool


@dataclass(frozen=True, slots=True, kw_only=True)
class RunRetryScheduled(RunEvent):
    """The coordinator decided to retry: ``attempt`` is the *upcoming* attempt, which
    becomes ready at ``retry_at``. The forecaster needs this to know the task is
    waiting for its backoff rather than failed or running."""

    retry_at: float


@dataclass(frozen=True, slots=True, kw_only=True)
class TaskFailed(RunEvent):
    """A task failed for good: no attempts left, or the error is not worth retrying.

    ``RunFailed`` is about one attempt and may be followed by a retry; this one is the
    coordinator's final verdict, the thing people get alerted about. ``skipped`` are
    the descendants that will not run because of it.
    """

    error: str
    skipped: tuple[str, ...]


@dataclass(frozen=True, slots=True, kw_only=True)
class PipelineFinished(Event):
    pipeline_run_id: int
    root_task: str
    status: RunStatus
    finished_at: float


@dataclass(frozen=True, slots=True, kw_only=True)
class SlaAtRisk(Event):
    pipeline_run_id: int
    root_task: str
    late_by: float
    bottleneck: str
    preliminary: bool
    """The forecast rests on little history (low confidence). The alert is still
    sent, but marked, rather than suppressed."""
    deadline_probability: float | None = None
    """Monte Carlo probability of finishing before the deadline (None when MC is off)."""


@dataclass(frozen=True, slots=True, kw_only=True)
class SlaRecovered(Event):
    pipeline_run_id: int
    root_task: str


@dataclass(frozen=True, slots=True, kw_only=True)
class TaskOverrun(Event):
    """A running task has gone far past its usual duration.

    Published once when the attempt crosses the threshold, then as a reminder each
    time the threshold doubles. Independent of any deadline: a hang is worth knowing
    about on its own.
    """

    pipeline_run_id: int
    root_task: str
    task_id: str
    elapsed: float
    """Seconds the current attempt has been running."""
    typical: float
    """Median of the task's recorded durations, seconds."""
    reminder: bool = False
    """``True`` for the repeats after the first alert of this attempt."""


E = TypeVar("E", bound=Event)
Subscriber = Callable[[E], Awaitable[None] | None]


class EventBus:
    """Delivers each published event to the subscribers of its type.

    Delivery is sequential, in subscription order, and ``publish`` returns only after
    every subscriber has handled the event. That gives a predictable order (storage
    records a status before the coordinator acts on it, if subscribed first) and
    makes tests deterministic. The price: a slow subscriber delays the publisher, so
    slow work (network calls) must be pushed to the subscriber's own queue — the
    notifier does exactly that.

    A subscriber that raises is logged and skipped; the remaining subscribers and the
    publisher are unaffected.

    Subscribers may be plain functions or coroutine functions.

    Complexity: ``publish`` O(S) for S subscriptions (``isinstance`` per subscription;
    S is a handful, so a per-type index is not worth it).
    """

    def __init__(self) -> None:
        # One list rather than dict[type, list]: keeps the global subscription order
        # across types, and base-class subscriptions need no MRO walk.
        # Subscriber[Any]: each subscriber accepts only its own event type, which the
        # list cannot express; publish() upholds it by checking isinstance first.
        self._subscriptions: list[tuple[type[Event], Subscriber[Any]]] = []

    def subscribe(self, event_type: type[E], subscriber: Subscriber[E]) -> Callable[[], None]:
        """Call ``subscriber`` for every published ``event_type`` (subclasses included).

        Returns a function that removes this subscription.
        """
        entry: tuple[type[Event], Subscriber[Any]] = (event_type, subscriber)
        self._subscriptions.append(entry)

        def unsubscribe() -> None:
            # By identity, not ==: the same function subscribed twice gives two equal
            # tuples, and each unsubscribe must remove its own one. Idempotent.
            for i, existing in enumerate(self._subscriptions):
                if existing is entry:
                    del self._subscriptions[i]
                    return

        return unsubscribe

    async def publish(self, event: Event) -> None:
        """Deliver ``event`` to its subscribers; never raises because of them."""
        # Snapshot: a subscriber may (un)subscribe while we iterate.
        for event_type, subscriber in list(self._subscriptions):
            if not isinstance(event, event_type):
                continue
            try:
                result = subscriber(event)
                if inspect.isawaitable(result):
                    await result
            except Exception:
                # Exception, not BaseException: cancelling the publisher must still
                # cancel it instead of being logged and swallowed here.
                logger.exception(
                    "subscriber %s failed on %s", _name(subscriber), type(event).__name__
                )


def _name(subscriber: object) -> str:
    return getattr(subscriber, "__qualname__", repr(subscriber))
