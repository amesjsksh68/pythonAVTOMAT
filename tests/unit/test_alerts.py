"""Alerts: message wording, and delivery that never holds up the publisher."""

from __future__ import annotations

import asyncio
import logging

import pytest

from taskflow.core.events import (
    EventBus,
    PipelineFinished,
    RunStarted,
    SlaAtRisk,
    SlaRecovered,
    TaskFailed,
)
from taskflow.models import RunStatus
from taskflow.notify.alerts import PRELIMINARY, Alerts, format_alert
from taskflow.notify.console import ConsoleNotifier


class RecordingNotifier:
    def __init__(self) -> None:
        self.sent: list[str] = []
        self.gate = asyncio.Event()
        self.gate.set()

    async def send(self, text: str) -> None:
        await self.gate.wait()
        if "explode" in text:
            raise ConnectionError("telegram is down")
        self.sent.append(text)


def failed(task_id: str = "fetch", skipped: tuple[str, ...] = ("stats",)) -> TaskFailed:
    return TaskFailed(
        run_id=3,
        pipeline_run_id=7,
        task_id=task_id,
        attempt=3,
        error="TransientError: 503",
        skipped=skipped,
    )


def finished(status: RunStatus) -> PipelineFinished:
    return PipelineFinished(pipeline_run_id=7, root_task="fetch", status=status, finished_at=1.0)


def test_final_failure_names_the_task_the_error_and_the_skipped() -> None:
    text = format_alert(failed())

    assert text == (
        "[FAILED] Задача fetch упала окончательно (прогон #7, попытка 3): TransientError: 503"
        "\nПропущены: stats"
    )
    assert "Пропущены" not in (format_alert(failed(skipped=())) or "")


def test_sla_at_risk_names_the_lag_and_the_bottleneck() -> None:
    risk = SlaAtRisk(
        pipeline_run_id=7, root_task="fetch", late_by=420, bottleneck="report", preliminary=False
    )

    assert format_alert(risk) == (
        "[SLA] Пайплайн fetch (#7) может опоздать на 7 мин; узкое место: report"
    )


def test_preliminary_alert_is_marked_not_suppressed() -> None:
    risk = SlaAtRisk(
        pipeline_run_id=7, root_task="fetch", late_by=20, bottleneck="report", preliminary=True
    )

    text = format_alert(risk)

    assert text is not None
    assert text.endswith(PRELIMINARY)
    assert "1 мин" in text  # under a minute still reads as a minute, not "0 мин"


def test_recovery_and_pipeline_end() -> None:
    assert format_alert(SlaRecovered(pipeline_run_id=7, root_task="fetch")) == (
        "[SLA] Пайплайн fetch (#7) снова успевает к дедлайну"
    )
    assert format_alert(finished(RunStatus.SUCCESS)) == (
        "[SUCCESS] Пайплайн fetch (#7) завершён успешно"
    )
    assert format_alert(finished(RunStatus.FAILED)) == (
        "[FAILED] Пайплайн fetch (#7) завершён с ошибками"
    )
    assert format_alert(finished(RunStatus.CANCELLED)) == "[CANCELLED] Пайплайн fetch (#7) отменён"


def test_routine_events_are_not_alerts() -> None:
    started = RunStarted(run_id=1, pipeline_run_id=7, task_id="fetch", attempt=1, started_at=1.0)

    assert format_alert(started) is None


async def test_publisher_does_not_wait_for_a_slow_notifier() -> None:
    notifier = RecordingNotifier()
    notifier.gate.clear()  # sending blocks until the test opens the gate
    alerts, bus = Alerts(notifier), EventBus()
    alerts.subscribe(bus)
    await alerts.start()

    async with asyncio.timeout(1):
        await bus.publish(failed())  # returns although the notifier is stuck
    assert notifier.sent == []

    notifier.gate.set()
    await alerts.stop()
    assert len(notifier.sent) == 1


async def test_failed_delivery_is_logged_and_the_next_one_goes_out(
    caplog: pytest.LogCaptureFixture,
) -> None:
    notifier = RecordingNotifier()
    alerts, bus = Alerts(notifier), EventBus()
    alerts.subscribe(bus)
    await alerts.start()

    await bus.publish(failed(task_id="explode"))
    await bus.publish(failed(task_id="fetch"))
    await alerts.stop()

    assert [text.split()[2] for text in notifier.sent] == ["fetch"]
    assert "alert not delivered" in caplog.text


async def test_full_queue_drops_instead_of_blocking(caplog: pytest.LogCaptureFixture) -> None:
    notifier = RecordingNotifier()
    alerts = Alerts(notifier, queue_size=2)  # not started: nothing drains the queue

    for _ in range(3):
        alerts.on_event(failed())

    assert "alert dropped" in caplog.text


async def test_stop_gives_up_on_a_stuck_notifier() -> None:
    notifier = RecordingNotifier()
    notifier.gate.clear()
    alerts = Alerts(notifier, drain_timeout=0.01)
    await alerts.start()
    alerts.on_event(failed())

    async with asyncio.timeout(1):
        await alerts.stop()

    assert notifier.sent == []
    await alerts.stop()  # idempotent


async def test_console_notifier_logs_at_warning(caplog: pytest.LogCaptureFixture) -> None:
    with caplog.at_level(logging.WARNING, logger="taskflow.alerts"):
        await ConsoleNotifier().send("hello")

    assert caplog.records[-1].levelno == logging.WARNING
    assert caplog.records[-1].getMessage() == "ALERT hello"
