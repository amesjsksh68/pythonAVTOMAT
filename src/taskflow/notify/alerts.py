"""Alerts: which events people hear about, in what words, and delivery off the hot path.

``Alerts`` subscribes to the EventBus (the core never calls it — PLAN.md 3.2.4). The
bus delivers events synchronously and waits for every subscriber, so a subscriber that
talked to Telegram inline would make the coordinator wait for the network. Instead
``on_event`` only formats the message and puts it on its own ``asyncio.Queue``; a
separate worker task sends from the queue. A slow or broken ``Notifier`` therefore
costs the core nothing: at worst messages pile up (bounded) and are dropped.

Only what someone must act on is sent: a task that failed for good, a task running far
longer than usual, SLA risk and recovery, and the end of a pipeline.
"""

from __future__ import annotations

import asyncio
import contextlib
import logging

from taskflow.core.events import (
    Event,
    EventBus,
    PipelineFinished,
    SlaAtRisk,
    SlaRecovered,
    TaskFailed,
    TaskOverrun,
)
from taskflow.core.ports import Notifier
from taskflow.models import RunStatus

logger = logging.getLogger(__name__)

DEFAULT_QUEUE_SIZE = 1000
DEFAULT_DRAIN_TIMEOUT = 5.0
PRELIMINARY = "(предварительно: мало истории)"


def format_alert(event: Event) -> str | None:
    """The message for ``event``, or ``None`` if nobody needs to hear about it."""
    if isinstance(event, TaskFailed):
        text = (
            f"[FAILED] Задача {event.task_id} упала окончательно "
            f"(прогон #{event.pipeline_run_id}, попытка {event.attempt}): {event.error}"
        )
        if event.skipped:
            text += f"\nПропущены: {', '.join(event.skipped)}"
        return text
    if isinstance(event, SlaAtRisk):
        chance = (
            ""
            if event.deadline_probability is None
            else f" (шанс успеть {_percent(event.deadline_probability)})"
        )
        text = (
            f"[SLA] Пайплайн {event.root_task} (#{event.pipeline_run_id}) может опоздать "
            f"на {_minutes(event.late_by)}{chance}; узкое место: {event.bottleneck}"
        )
        return f"{text} {PRELIMINARY}" if event.preliminary else text
    if isinstance(event, TaskOverrun):
        still = "всё ещё идёт, уже" if event.reminder else "идёт уже"
        return (
            f"[SLOW] Задача {event.task_id} {still} {_duration(event.elapsed)}"
            f"{_how_much_longer(event.elapsed, event.typical)}; "
            f"пайплайн {event.root_task} (#{event.pipeline_run_id})"
        )
    if isinstance(event, SlaRecovered):
        return (
            f"[SLA] Пайплайн {event.root_task} (#{event.pipeline_run_id}) снова успевает к дедлайну"
        )
    if isinstance(event, PipelineFinished):
        verdict = {
            RunStatus.SUCCESS: "завершён успешно",
            RunStatus.FAILED: "завершён с ошибками",
            RunStatus.CANCELLED: "отменён",
        }.get(event.status, str(event.status))
        return f"[{event.status}] Пайплайн {event.root_task} (#{event.pipeline_run_id}) {verdict}"
    return None


def _minutes(seconds: float) -> str:
    minutes = max(1, round(seconds / 60))
    return f"{minutes} мин"


def _percent(p: float) -> str:
    """'35 %'; never '0 %' or '100 %' unless certain: '<1 %', '>99 %'."""
    if 0 < p < 0.01:
        return "<1 %"
    if 0.99 < p < 1:
        return ">99 %"
    return f"{round(p * 100)} %"


def _duration(seconds: float) -> str:
    """Seconds under 1.5 min, then minutes, then hours and minutes."""
    if seconds < 90:
        return f"{max(1, round(seconds))} с"
    if seconds < 3600:
        return _minutes(seconds)
    hours, rest = divmod(round(seconds / 60), 60)
    return f"{hours} ч {rest} мин" if rest else f"{hours} ч"


def _how_much_longer(elapsed: float, typical: float) -> str:
    """', в 15 раз дольше обычного (обычно 1 мин)'; no ratio for a near-instant task."""
    if typical < 1:
        return ", обычно меньше секунды"
    n = int(elapsed // typical)  # rounded down: never overstate the slowdown
    return f", в {n} {_times(n)} дольше обычного (обычно {_duration(typical)})"


def _times(n: int) -> str:
    """Russian plural of "раз" after a number: 2-4 раза, otherwise раз (12-14 раз)."""
    return "раза" if n % 10 in (2, 3, 4) and n % 100 not in (12, 13, 14) else "раз"


class Alerts:
    """EventBus subscriber with its own queue and sender task.

    ``start()`` / ``stop()`` are called by the app's lifespan. ``stop`` first gives
    queued messages ``drain_timeout`` seconds to go out — an alert about the last
    failure before shutdown is the one most worth sending.
    """

    def __init__(
        self,
        notifier: Notifier,
        *,
        queue_size: int = DEFAULT_QUEUE_SIZE,
        drain_timeout: float = DEFAULT_DRAIN_TIMEOUT,
    ) -> None:
        self._notifier = notifier
        self._queue: asyncio.Queue[str] = asyncio.Queue(maxsize=queue_size)
        self._drain_timeout = drain_timeout
        self._worker: asyncio.Task[None] | None = None

    def subscribe(self, bus: EventBus) -> None:
        bus.subscribe(Event, self.on_event)

    def on_event(self, event: Event) -> None:
        """Bus callback: format and enqueue, never wait. Plain function on purpose."""
        text = format_alert(event)
        if text is None:
            return
        try:
            self._queue.put_nowait(text)
        except asyncio.QueueFull:
            # Bounded: a dead notifier must not grow memory without limit.
            logger.error("alert dropped, queue full: %s", text)

    async def start(self) -> None:
        self._worker = asyncio.create_task(self._send_forever(), name="alerts")

    async def stop(self) -> None:
        if self._worker is None:
            return
        with contextlib.suppress(TimeoutError):
            async with asyncio.timeout(self._drain_timeout):
                await self._queue.join()
        self._worker.cancel()
        with contextlib.suppress(asyncio.CancelledError):
            await self._worker
        self._worker = None

    async def _send_forever(self) -> None:
        while True:
            text = await self._queue.get()
            try:
                await self._notifier.send(text)
            except Exception:
                # Logged and dropped: retrying a broken channel forever would only
                # delay the alerts behind this one.
                logger.exception("alert not delivered")
            finally:
                self._queue.task_done()
