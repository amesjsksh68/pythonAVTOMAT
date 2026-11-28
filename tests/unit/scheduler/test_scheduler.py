"""Heap mechanics, driven synchronously through ``pop_due`` (no event loop needed)."""

import heapq

import pytest

from taskflow.core.scheduler import DEFAULT_COMPACT_MIN_GARBAGE, Entry, Scheduler
from tests.fakes import FakeClock

FIFO_KEYS = ["k5", "k2", "k7", "k0", "k6", "k3", "k1", "k4"]


async def _never_called(key: str) -> None:
    raise AssertionError(f"on_due must not run in heap-only tests: {key}")


def make_scheduler(compact_min_garbage: int = DEFAULT_COMPACT_MIN_GARBAGE) -> Scheduler:
    return Scheduler(FakeClock(), _never_called, compact_min_garbage=compact_min_garbage)


def drain(scheduler: Scheduler, now: float) -> list[str]:
    keys: list[str] = []
    while (key := scheduler.pop_due(now)) is not None:
        keys.append(key)
    return keys


def test_entries_order_by_time_then_seq_ignoring_key() -> None:
    assert Entry(1.0, 5, "z") < Entry(2.0, 0, "a")
    assert Entry(1.0, 0, "z") < Entry(1.0, 1, "a")


def test_pops_in_time_order() -> None:
    scheduler = make_scheduler()
    for key, t in [("c", 3.0), ("a", 1.0), ("b", 2.0)]:
        scheduler.schedule(key, t)

    assert drain(scheduler, now=10.0) == ["a", "b", "c"]
    assert len(scheduler) == 0


def test_fifo_for_equal_time() -> None:
    scheduler = make_scheduler()
    # 8 keys, not in sorted order: with fewer equal items heapq can keep insertion
    # order by accident, and sorted names would hide a comparison by key
    for key in FIFO_KEYS:
        scheduler.schedule(key, 5.0)

    assert drain(scheduler, now=5.0) == FIFO_KEYS


def test_nothing_due_before_run_at() -> None:
    scheduler = make_scheduler()
    scheduler.schedule("a", 5.0)

    assert scheduler.pop_due(4.99) is None
    assert scheduler.pop_due(5.0) == "a"
    assert scheduler.pop_due(5.0) is None


def test_tracks_live_keys() -> None:
    scheduler = make_scheduler()
    scheduler.schedule("a", 5.0)

    assert "a" in scheduler
    assert scheduler.next_run_at("a") == 5.0
    assert scheduler.next_run_at("missing") is None
    scheduler.pop_due(5.0)
    assert "a" not in scheduler


def test_cancelled_key_is_not_popped() -> None:
    scheduler = make_scheduler()
    scheduler.schedule("a", 1.0)
    scheduler.schedule("b", 2.0)

    assert scheduler.cancel("a") is True
    assert "a" not in scheduler
    assert drain(scheduler, now=10.0) == ["b"]


def test_cancel_unknown_key_returns_false() -> None:
    scheduler = make_scheduler()
    assert scheduler.cancel("missing") is False
    scheduler.schedule("a", 1.0)
    scheduler.cancel("a")
    assert scheduler.cancel("a") is False


def test_cancel_is_lazy_and_garbage_is_dropped_on_surfacing() -> None:
    scheduler = make_scheduler()
    scheduler.schedule("a", 1.0)
    scheduler.schedule("b", 2.0)
    scheduler.cancel("a")

    # flagged, not removed: the heap still physically holds the dead entry
    assert scheduler.heap_size == 2
    assert scheduler.cancelled_count == 1

    assert scheduler.pop_due(now=1.5) is None
    assert scheduler.heap_size == 1
    assert scheduler.cancelled_count == 0


def test_reschedule_replaces_tick_without_duplicate() -> None:
    scheduler = make_scheduler()
    scheduler.schedule("a", 10.0)
    scheduler.schedule("a", 20.0)

    assert len(scheduler) == 1
    assert scheduler.next_run_at("a") == 20.0
    assert scheduler.pop_due(now=15.0) is None
    assert drain(scheduler, now=30.0) == ["a"]


def test_reschedule_to_earlier_time() -> None:
    scheduler = make_scheduler()
    scheduler.schedule("a", 20.0)
    scheduler.schedule("a", 5.0)

    assert drain(scheduler, now=5.0) == ["a"]
    assert drain(scheduler, now=30.0) == []


def test_compaction_triggers_past_half_of_heap() -> None:
    scheduler = make_scheduler()
    for i in range(200):
        scheduler.schedule(f"k{i}", float(i))

    # 100 dead of 200 is exactly half: not yet more than half, no compaction
    for i in range(100):
        scheduler.cancel(f"k{i}")
    assert scheduler.heap_size == 200
    assert scheduler.cancelled_count == 100

    scheduler.cancel("k100")
    assert scheduler.heap_size == 99
    assert scheduler.cancelled_count == 0


def test_no_compaction_below_absolute_floor() -> None:
    scheduler = make_scheduler()
    for i in range(DEFAULT_COMPACT_MIN_GARBAGE + 1):
        scheduler.schedule(f"k{i}", float(i))
    # every entry dead (far more than half), but garbage == floor, not above it
    for i in range(DEFAULT_COMPACT_MIN_GARBAGE):
        scheduler.cancel(f"k{i}")
    assert scheduler.cancelled_count == DEFAULT_COMPACT_MIN_GARBAGE


def test_compaction_preserves_order_and_live_set() -> None:
    scheduler = make_scheduler(compact_min_garbage=4)
    # interleave times so survivors are scattered across the heap array
    for i in range(50):
        scheduler.schedule(f"k{i}", float((i * 37) % 50))
    cancelled = {f"k{i}" for i in range(50) if i % 5 != 0}
    for key in cancelled:
        scheduler.cancel(key)

    assert scheduler.heap_size < 50  # compaction actually happened
    survivors = [f"k{i}" for i in range(50) if i % 5 == 0]
    expected = sorted(survivors, key=lambda k: (int(k[1:]) * 37) % 50)
    assert drain(scheduler, now=100.0) == expected
    assert len(scheduler) == 0


def test_repeated_rescheduling_keeps_heap_bounded() -> None:
    scheduler = make_scheduler()
    for i in range(10_000):
        scheduler.schedule("hot", float(i))
    # without compaction this would be 10 000 entries, one live
    assert scheduler.heap_size <= 2 * DEFAULT_COMPACT_MIN_GARBAGE + 2
    assert drain(scheduler, now=1e9) == ["hot"]


def test_schedule_many_orders_like_individual_schedules() -> None:
    scheduler = make_scheduler()
    scheduler.schedule("old", 5.0)
    scheduler.schedule("moved", 0.5)

    scheduler.schedule_many([("c", 3.0), ("moved", 4.0), ("a", 1.0), ("b", 2.0), ("a2", 1.0)])

    assert drain(scheduler, now=10.0) == ["a", "a2", "b", "c", "moved", "old"]
    assert scheduler.heap_size == 0  # the replaced "moved" was dropped on surfacing


def test_schedule_many_keeps_fifo_among_equal_times() -> None:
    scheduler = make_scheduler()

    scheduler.schedule_many((key, 1.0) for key in FIFO_KEYS)

    assert drain(scheduler, now=1.0) == FIFO_KEYS


def test_schedule_many_uses_one_heapify(monkeypatch: pytest.MonkeyPatch) -> None:
    scheduler = make_scheduler()
    calls = {"heapify": 0, "heappush": 0}
    real_heapify, real_push = heapq.heapify, heapq.heappush

    def counting_heapify(heap: list[Entry]) -> None:
        calls["heapify"] += 1
        real_heapify(heap)

    def counting_push(heap: list[Entry], item: Entry) -> None:
        calls["heappush"] += 1
        real_push(heap, item)

    monkeypatch.setattr(heapq, "heapify", counting_heapify)
    monkeypatch.setattr(heapq, "heappush", counting_push)

    scheduler.schedule_many((f"k{i}", float(i % 7)) for i in range(100))

    assert calls == {"heapify": 1, "heappush": 0}
    assert len(scheduler) == 100
