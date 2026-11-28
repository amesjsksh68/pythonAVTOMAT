"""EventBus delivery: routing by type, order, sync/async subscribers, isolation."""

import asyncio
import logging

import pytest

from taskflow.core.events import (
    Event,
    EventBus,
    PipelineFinished,
    RunEvent,
    RunFailed,
    RunRetryScheduled,
    RunStarted,
    RunSucceeded,
    SlaAtRisk,
)
from taskflow.models import RunStatus

STARTED = RunStarted(run_id=1, pipeline_run_id=10, task_id="a", attempt=1, started_at=0.0)
SUCCEEDED = RunSucceeded(
    run_id=1,
    pipeline_run_id=10,
    task_id="a",
    attempt=1,
    started_at=2.0,
    finished_at=5.5,
    duration=3.5,
)
FINISHED = PipelineFinished(
    pipeline_run_id=10, root_task="a", status=RunStatus.SUCCESS, finished_at=6.0
)


async def test_delivers_only_matching_type() -> None:
    bus = EventBus()
    got: list[Event] = []
    bus.subscribe(RunStarted, got.append)

    await bus.publish(SUCCEEDED)
    await bus.publish(STARTED)

    assert got == [STARTED]


async def test_base_class_subscription_receives_subclasses() -> None:
    bus = EventBus()
    runs: list[Event] = []
    everything: list[Event] = []
    bus.subscribe(RunEvent, runs.append)
    bus.subscribe(Event, everything.append)

    for event in (STARTED, SUCCEEDED, FINISHED):
        await bus.publish(event)

    assert runs == [STARTED, SUCCEEDED]
    assert everything == [STARTED, SUCCEEDED, FINISHED]


async def test_subscribers_run_in_subscription_order_across_types() -> None:
    bus = EventBus()
    order: list[str] = []
    bus.subscribe(Event, lambda e: order.append("all"))
    bus.subscribe(RunStarted, lambda e: order.append("started"))
    bus.subscribe(RunEvent, lambda e: order.append("runs"))

    await bus.publish(STARTED)

    assert order == ["all", "started", "runs"]


async def test_async_subscriber_is_awaited_before_publish_returns() -> None:
    bus = EventBus()
    done: list[RunStarted] = []

    async def slow(event: RunStarted) -> None:
        await asyncio.sleep(0)
        done.append(event)

    bus.subscribe(RunStarted, slow)
    await bus.publish(STARTED)

    assert done == [STARTED]


async def test_failing_subscriber_is_logged_and_others_still_run(
    caplog: pytest.LogCaptureFixture,
) -> None:
    bus = EventBus()
    got: list[Event] = []

    def broken(event: Event) -> None:
        raise RuntimeError("telegram is down")

    async def broken_async(event: Event) -> None:
        raise RuntimeError("async down")

    bus.subscribe(Event, broken)
    bus.subscribe(Event, broken_async)
    bus.subscribe(Event, got.append)

    with caplog.at_level(logging.ERROR, logger="taskflow.core.events"):
        await bus.publish(STARTED)

    assert got == [STARTED]
    messages = [r.getMessage() for r in caplog.records]
    assert any("broken" in m and "RunStarted" in m for m in messages)
    assert any("broken_async" in m for m in messages)
    assert all(r.exc_info for r in caplog.records)


async def test_cancellation_is_not_swallowed() -> None:
    bus = EventBus()

    async def cancelled(event: Event) -> None:
        raise asyncio.CancelledError

    bus.subscribe(Event, cancelled)

    with pytest.raises(asyncio.CancelledError):
        await bus.publish(STARTED)


async def test_unsubscribe_removes_only_its_own_subscription() -> None:
    bus = EventBus()
    got: list[Event] = []
    first = bus.subscribe(Event, got.append)
    bus.subscribe(Event, got.append)

    first()
    first()  # idempotent
    await bus.publish(STARTED)

    assert got == [STARTED]


async def test_subscribing_during_publish_does_not_affect_current_delivery() -> None:
    bus = EventBus()
    late: list[Event] = []

    def subscribe_more(event: Event) -> None:
        bus.subscribe(Event, late.append)

    bus.subscribe(Event, subscribe_more)
    await bus.publish(STARTED)
    assert late == []

    await bus.publish(SUCCEEDED)
    assert late == [SUCCEEDED]


def test_events_are_immutable_values() -> None:
    with pytest.raises(AttributeError):
        STARTED.task_id = "b"  # type: ignore[misc]
    assert (
        RunStarted(run_id=1, pipeline_run_id=10, task_id="a", attempt=1, started_at=0.0) == STARTED
    )


def test_duration_is_independent_of_wall_timestamps() -> None:
    # A wall-clock jump during the run: the stamps disagree with the measured time,
    # and the event keeps both as they are instead of deriving one from the other.
    jumped = RunSucceeded(
        run_id=1,
        pipeline_run_id=10,
        task_id="a",
        attempt=1,
        started_at=1_000.0,
        finished_at=1_000.0 - 3_600.0 + 3.0,
        duration=3.0,
    )
    assert jumped.duration == 3.0


def test_run_failed_carries_classification() -> None:
    failed = RunFailed(
        run_id=1,
        pipeline_run_id=10,
        task_id="a",
        attempt=2,
        started_at=0.0,
        finished_at=1.0,
        duration=1.0,
        error="TimeoutError",
        retryable=True,
    )
    assert failed.retryable
    assert isinstance(failed, RunEvent)


def test_retry_scheduled_is_a_run_event() -> None:
    retry = RunRetryScheduled(
        run_id=1, pipeline_run_id=10, task_id="a", attempt=2, retry_at=1_000.0
    )
    assert isinstance(retry, RunEvent)


async def test_retry_scheduled_reaches_run_event_subscribers() -> None:
    bus = EventBus()
    runs: list[RunEvent] = []
    bus.subscribe(RunEvent, runs.append)
    retry = RunRetryScheduled(
        run_id=1, pipeline_run_id=10, task_id="a", attempt=2, retry_at=1_000.0
    )

    await bus.publish(retry)

    assert runs == [retry]


def test_sla_at_risk_carries_preliminary_flag() -> None:
    alert = SlaAtRisk(
        pipeline_run_id=10, root_task="a", late_by=300.0, bottleneck="b", preliminary=True
    )
    assert alert.preliminary
