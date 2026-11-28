"""The scheduler's main loop, driven by FakeClock: instant and deterministic."""

import asyncio
import logging
from collections.abc import AsyncIterator, Callable

import pytest

from taskflow.core.scheduler import Scheduler
from tests.fakes import FakeClock

FIFO_KEYS = ["k5", "k2", "k7", "k0", "k6", "k3", "k1", "k4"]


class Harness:
    """A running scheduler that records ``(key, now)`` for every fired key."""

    def __init__(self) -> None:
        self.clock = FakeClock()
        self.fired: list[tuple[str, float]] = []
        self.hook: Callable[[str], None] | None = None
        self.scheduler = Scheduler(self.clock, self._on_due)
        self.loop_task: asyncio.Task[None] | None = None

    async def _on_due(self, key: str) -> None:
        self.fired.append((key, self.clock.now()))
        if self.hook is not None:
            self.hook(key)

    async def start(self) -> None:
        self.loop_task = asyncio.create_task(self.scheduler.run())
        await self.clock.advance(0)  # let the loop reach its first wait

    @property
    def fired_keys(self) -> list[str]:
        return [key for key, _ in self.fired]


@pytest.fixture
async def h() -> AsyncIterator[Harness]:
    harness = Harness()
    yield harness
    if harness.loop_task is not None:
        # A crashed loop would already be done here; fail loudly instead of hiding it.
        assert not harness.loop_task.done(), "scheduler loop exited unexpectedly"
        harness.loop_task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await harness.loop_task


async def test_fires_in_time_order_at_their_times(h: Harness) -> None:
    for key, t in [("c", 3.0), ("a", 1.0), ("b", 2.0)]:
        h.scheduler.schedule(key, t)
    await h.start()

    await h.clock.advance(10)

    assert h.fired == [("a", 1.0), ("b", 2.0), ("c", 3.0)]
    assert len(h.scheduler) == 0


async def test_fifo_for_equal_time(h: Harness) -> None:
    await h.start()
    # 8 keys, not in sorted order: with fewer equal items heapq can keep insertion
    # order by accident, and sorted names would hide a comparison by key
    for key in FIFO_KEYS:
        h.scheduler.schedule(key, 5.0)

    await h.clock.advance(5)

    assert h.fired_keys == FIFO_KEYS


async def test_does_not_fire_early(h: Harness) -> None:
    h.scheduler.schedule("a", 5.0)
    await h.start()

    await h.clock.advance(4.999)
    assert h.fired == []
    await h.clock.advance(0.001)
    assert h.fired == [("a", 5.0)]


async def test_urgent_task_wakes_the_loop(h: Harness) -> None:
    h.scheduler.schedule("later", 100.0)
    await h.start()
    assert h.clock.sleepers == 1  # the loop is asleep until t=100

    h.scheduler.schedule("urgent", 5.0)
    await h.clock.advance(5)

    assert h.fired == [("urgent", 5.0)]
    await h.clock.advance(95)
    assert h.fired_keys == ["urgent", "later"]


async def test_scheduling_into_empty_scheduler_wakes_the_loop(h: Harness) -> None:
    await h.start()
    h.scheduler.schedule("a", 1.0)

    await h.clock.advance(1)

    assert h.fired == [("a", 1.0)]


async def test_cancelled_key_does_not_run(h: Harness) -> None:
    h.scheduler.schedule("a", 5.0)
    h.scheduler.schedule("b", 6.0)
    h.scheduler.cancel("a")
    await h.start()

    await h.clock.advance(10)

    assert h.fired_keys == ["b"]


async def test_cancel_while_loop_sleeps_on_that_key(h: Harness) -> None:
    h.scheduler.schedule("a", 5.0)
    await h.start()
    assert h.clock.sleepers == 1

    h.scheduler.cancel("a")
    await h.clock.advance(10)

    assert h.fired == []
    assert h.clock.sleepers == 0  # back to waiting on the event, not on the clock


async def test_reschedule_does_not_create_duplicate(h: Harness) -> None:
    h.scheduler.schedule("a", 10.0)
    await h.start()

    h.scheduler.schedule("a", 20.0)
    await h.clock.advance(30)

    assert h.fired == [("a", 20.0)]


async def test_compaction_during_run_keeps_correct_order(h: Harness) -> None:
    for i in range(200):
        h.scheduler.schedule(f"k{i:03}", float(i + 1))
    await h.start()

    for i in range(200):
        if i % 4 != 0:
            h.scheduler.cancel(f"k{i:03}")
    assert h.scheduler.heap_size < 200  # compaction ran while the loop was asleep

    await h.clock.advance(300)

    assert h.fired == [(f"k{i:03}", float(i + 1)) for i in range(0, 200, 4)]


async def test_empty_heap_does_not_spin(h: Harness, monkeypatch: pytest.MonkeyPatch) -> None:
    iterations = 0
    original = h.scheduler._discard_cancelled_top

    def counting() -> None:
        nonlocal iterations
        iterations += 1
        original()

    monkeypatch.setattr(h.scheduler, "_discard_cancelled_top", counting)
    await h.start()

    for _ in range(1000):
        await asyncio.sleep(0)

    # one pass to find the heap empty, then blocked on the event: no busy loop
    assert iterations == 1
    assert h.clock.sleepers == 0


async def test_loop_returns_to_idle_after_draining(h: Harness) -> None:
    h.scheduler.schedule("a", 1.0)
    await h.start()
    await h.clock.advance(1)

    assert h.fired_keys == ["a"]
    assert h.clock.sleepers == 0
    assert h.loop_task is not None
    assert not h.loop_task.done()


async def test_on_due_can_reschedule_itself(h: Harness) -> None:
    # interval-style task: each run books the next one
    h.hook = lambda key: h.scheduler.schedule(key, h.clock.now() + 10)
    h.scheduler.schedule("tick", 10.0)
    await h.start()

    await h.clock.advance(35)

    assert h.fired == [("tick", 10.0), ("tick", 20.0), ("tick", 30.0)]
    assert h.scheduler.next_run_at("tick") == 40.0


async def test_failing_callback_is_logged_and_loop_continues(
    h: Harness, caplog: pytest.LogCaptureFixture
) -> None:
    def explode(key: str) -> None:
        if key == "bad":
            raise RuntimeError("boom")

    h.hook = explode
    h.scheduler.schedule("bad", 1.0)
    h.scheduler.schedule("good", 2.0)
    await h.start()

    with caplog.at_level(logging.ERROR, logger="taskflow.core.scheduler"):
        await h.clock.advance(5)

    assert h.fired_keys == ["bad", "good"]
    [record] = caplog.records
    assert "on_due:bad" in record.getMessage()
    assert record.exc_info is not None
    assert isinstance(record.exc_info[1], RuntimeError)


async def test_slow_callback_does_not_delay_next_tick(h: Harness) -> None:
    release = asyncio.Event()

    async def on_due(key: str) -> None:
        h.fired.append((key, h.clock.now()))
        if key == "slow":
            await release.wait()

    h.scheduler = Scheduler(h.clock, on_due)
    h.scheduler.schedule("slow", 1.0)
    h.scheduler.schedule("fast", 2.0)
    await h.start()

    await h.clock.advance(2)

    assert h.fired == [("slow", 1.0), ("fast", 2.0)]
    assert h.scheduler.in_flight == 1  # "slow" is still running, held by the scheduler
    release.set()
    await h.clock.advance(0)
    assert h.scheduler.in_flight == 0


async def test_cancelled_callback_is_not_reported_as_error(
    h: Harness, caplog: pytest.LogCaptureFixture
) -> None:
    async def on_due(key: str) -> None:
        raise asyncio.CancelledError

    h.scheduler = Scheduler(h.clock, on_due)
    h.scheduler.schedule("a", 1.0)
    await h.start()

    with caplog.at_level(logging.ERROR, logger="taskflow.core.scheduler"):
        await h.clock.advance(1)

    assert caplog.records == []
    assert h.scheduler.in_flight == 0


class EarlyClock(FakeClock):
    """Reports the deadline as reached while now() is still slightly before it,
    like asyncio timers that may fire up to one clock-resolution tick early."""

    EARLY_BY = 0.001

    def __init__(self) -> None:
        super().__init__()
        self.early_wakeups = 0

    async def sleep_until(self, t: float, wakeup: asyncio.Event) -> bool:
        if self.early_wakeups == 0 and not wakeup.is_set() and t > self.now():
            self.early_wakeups += 1
            self._now = t - self.EARLY_BY
            return False
        return await super().sleep_until(t, wakeup)


async def test_early_clock_wakeup_does_not_fire_early() -> None:
    clock = EarlyClock()
    fired: list[float] = []

    async def on_due(key: str) -> None:
        fired.append(clock.now())

    scheduler = Scheduler(clock, on_due)
    scheduler.schedule("a", 5.0)
    loop_task = asyncio.create_task(scheduler.run())
    await clock.advance(0)

    assert clock.early_wakeups == 1
    assert fired == []  # not due yet: the loop went back to sleep instead of firing
    await clock.advance(EarlyClock.EARLY_BY)
    assert fired == [5.0]

    loop_task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await loop_task


async def test_schedule_many_wakes_the_loop(h: Harness) -> None:
    await h.start()
    h.scheduler.schedule_many([("b", 2.0), ("a", 1.0)])

    await h.clock.advance(1)
    assert h.fired == [("a", 1.0)]
    await h.clock.advance(1)

    assert h.fired == [("a", 1.0), ("b", 2.0)]
