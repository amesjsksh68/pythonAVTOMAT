"""Executor: events, error classification, timeouts and the concurrency limit.

Event timestamps come from FakeClock. Timeouts use the event loop's real clock
(``asyncio.wait_for``), so those tests use timeouts of a few milliseconds.
"""

import asyncio
import logging
from typing import Any

import pytest

from taskflow.core.errors import PermanentError, TransientError
from taskflow.core.events import Event, EventBus, RunFailed, RunStarted, RunSucceeded
from taskflow.core.executor import Executor, Handler, Job, Outcome
from taskflow.handlers import builtin  # noqa: F401  (registers built-in handlers)
from taskflow.handlers.registry import HANDLERS
from tests.fakes import FakeClock

SHORT_TIMEOUT = 0.01


def job(handler: str = "work", run_id: int = 1, timeout: float = 5.0, **params: Any) -> Job:
    return Job(
        run_id=run_id,
        pipeline_run_id=100,
        task_id=f"task_{run_id}",
        attempt=1,
        handler=handler,
        params=params,
        timeout=timeout,
    )


def make(
    handlers: dict[str, Handler], max_concurrent: int = 4, clock: FakeClock | None = None
) -> tuple[Executor, list[Event]]:
    bus = EventBus()
    events: list[Event] = []
    bus.subscribe(Event, events.append)
    executor = Executor(handlers, bus, clock or FakeClock(), max_concurrent=max_concurrent)
    return executor, events


async def settle() -> None:
    for _ in range(20):
        await asyncio.sleep(0)


async def test_success_publishes_started_then_succeeded_with_clock_times() -> None:
    clock = FakeClock(t=100.0)
    received: list[dict[str, Any]] = []

    async def work(**params: Any) -> None:
        received.append(params)
        await clock.advance(3.0)

    executor, events = make({"work": work}, clock=clock)

    outcome = await executor.execute(job(x=1))

    assert received == [{"x": 1}]
    ids: dict[str, Any] = {"run_id": 1, "pipeline_run_id": 100, "task_id": "task_1", "attempt": 1}
    assert events == [
        RunStarted(**ids, started_at=100.0),
        RunSucceeded(**ids, started_at=100.0, finished_at=103.0),
    ]
    assert outcome is events[-1]


async def test_timeout_is_retryable() -> None:
    async def hang(**params: Any) -> None:
        await asyncio.Event().wait()

    executor, events = make({"work": hang})

    outcome = await executor.execute(job(timeout=SHORT_TIMEOUT))

    assert isinstance(outcome, RunFailed)
    assert outcome.retryable
    assert outcome.error == f"TimeoutError: timed out after {SHORT_TIMEOUT:g}s"
    assert events[-1] is outcome
    assert executor.running == 0


async def test_timeout_raised_by_handler_keeps_its_message() -> None:
    async def work(**params: Any) -> None:
        raise TimeoutError("upstream took too long")

    executor, _ = make({"work": work})

    outcome = await executor.execute(job())

    assert isinstance(outcome, RunFailed)
    assert outcome.retryable
    assert outcome.error == "TimeoutError: upstream took too long"


@pytest.mark.parametrize(
    ("exc", "retryable"),
    [
        (TransientError("503"), True),
        (PermanentError("404"), False),
        (ValueError("bug"), True),
    ],
    ids=["transient", "permanent", "unclassified"],
)
async def test_errors_are_classified(exc: Exception, retryable: bool) -> None:
    async def work(**params: Any) -> None:
        raise exc

    executor, events = make({"work": work})

    outcome = await executor.execute(job())

    assert isinstance(outcome, RunFailed)
    assert outcome.retryable is retryable
    assert outcome.error == f"{type(exc).__name__}: {exc}"
    assert [type(e) for e in events] == [RunStarted, RunFailed]


async def test_unclassified_error_is_logged_with_traceback(
    caplog: pytest.LogCaptureFixture,
) -> None:
    async def work(**params: Any) -> None:
        raise ValueError("bug")

    executor, _ = make({"work": work})

    with caplog.at_level(logging.ERROR, logger="taskflow.core.executor"):
        await executor.execute(job())

    [record] = caplog.records
    assert record.exc_info is not None
    assert record.task_id == "task_1"  # type: ignore[attr-defined]


async def test_classified_errors_are_not_logged_as_errors(
    caplog: pytest.LogCaptureFixture,
) -> None:
    async def work(**params: Any) -> None:
        raise TransientError("503")

    executor, _ = make({"work": work})

    with caplog.at_level(logging.ERROR, logger="taskflow.core.executor"):
        await executor.execute(job())

    assert caplog.records == []


async def test_unknown_handler_is_permanent() -> None:
    executor, _ = make({})

    outcome = await executor.execute(job(handler="nope"))

    assert isinstance(outcome, RunFailed)
    assert not outcome.retryable
    assert outcome.error == "PermanentError: unknown handler 'nope'"


async def test_semaphore_limits_concurrency() -> None:
    gate = asyncio.Event()
    active = 0
    peak = 0

    async def work(**params: Any) -> None:
        nonlocal active, peak
        active += 1
        peak = max(peak, active)
        await gate.wait()
        active -= 1

    executor, events = make({"work": work}, max_concurrent=3)
    tasks = [executor.submit(job(run_id=i)) for i in range(10)]
    await settle()

    assert (active, executor.running, executor.in_flight) == (3, 3, 10)
    # Waiting jobs have not "started": RunStarted is published only with a slot.
    assert sum(isinstance(e, RunStarted) for e in events) == 3

    gate.set()
    outcomes = await asyncio.gather(*tasks)

    assert peak == 3
    assert all(isinstance(o, RunSucceeded) for o in outcomes)
    assert (executor.running, executor.in_flight) == (0, 0)


async def test_waiting_for_a_slot_does_not_count_towards_timeout() -> None:
    gate = asyncio.Event()

    async def blocker(**params: Any) -> None:
        await gate.wait()

    async def quick(**params: Any) -> None:
        return None

    executor, _ = make({"blocker": blocker, "quick": quick}, max_concurrent=1)
    first = executor.submit(job("blocker", run_id=1))
    second = executor.submit(job("quick", run_id=2, timeout=SHORT_TIMEOUT))

    await asyncio.sleep(SHORT_TIMEOUT * 5)  # far longer than the second job's timeout
    gate.set()

    assert isinstance(await first, RunSucceeded)
    assert isinstance(await second, RunSucceeded)


async def test_slot_is_freed_before_outcome_subscribers_run() -> None:
    async def quick(**params: Any) -> None:
        return None

    bus = EventBus()
    executor = Executor({"quick": quick}, bus, FakeClock(), max_concurrent=1)
    seen_running: list[int] = []
    bus.subscribe(RunSucceeded, lambda e: seen_running.append(executor.running))

    await executor.execute(job("quick"))

    assert seen_running == [0]


async def test_cancellation_propagates_without_outcome() -> None:
    async def hang(**params: Any) -> None:
        await asyncio.Event().wait()

    executor, events = make({"work": hang})
    task = executor.submit(job())
    await settle()
    assert executor.running == 1

    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task

    assert [type(e) for e in events] == [RunStarted]
    assert (executor.running, executor.in_flight) == (0, 0)


async def test_crashed_task_is_logged(
    caplog: pytest.LogCaptureFixture, monkeypatch: pytest.MonkeyPatch
) -> None:
    async def quick(**params: Any) -> None:
        return None

    executor, _ = make({"work": quick})

    async def broken_execute(j: Job) -> Outcome:
        raise RuntimeError("executor bug")

    monkeypatch.setattr(executor, "execute", broken_execute)
    with caplog.at_level(logging.ERROR, logger="taskflow.core.executor"):
        task = executor.submit(job())
        await asyncio.gather(task, return_exceptions=True)
        await settle()

    assert any("executor task crashed" in r.getMessage() for r in caplog.records)
    assert executor.in_flight == 0


def test_max_concurrent_must_be_positive() -> None:
    with pytest.raises(ValueError, match="max_concurrent"):
        Executor({}, EventBus(), FakeClock(), max_concurrent=0)


async def test_runs_registered_builtin_handlers() -> None:
    executor, _ = make(dict(HANDLERS))

    ok = await executor.execute(job("sleep", seconds=0))
    flaky = await executor.execute(job("flaky", p=1))
    bad_params = await executor.execute(job("sleep", seconds="soon"))
    too_slow = await executor.execute(job("sleep", timeout=SHORT_TIMEOUT, seconds=10))

    assert isinstance(ok, RunSucceeded)
    assert isinstance(flaky, RunFailed)
    assert flaky.retryable
    assert isinstance(bad_params, RunFailed)
    assert not bad_params.retryable
    assert isinstance(too_slow, RunFailed)
    assert too_slow.retryable
