from taskflow.core.scheduler import Entry, Scheduler


def drain(scheduler: Scheduler, now: float) -> list[str]:
    keys: list[str] = []
    while (key := scheduler.pop_due(now)) is not None:
        keys.append(key)
    return keys


def test_entries_order_by_time_then_seq_ignoring_key() -> None:
    assert Entry(1.0, 5, "z") < Entry(2.0, 0, "a")
    assert Entry(1.0, 0, "z") < Entry(1.0, 1, "a")


def test_pops_in_time_order() -> None:
    scheduler = Scheduler()
    for key, t in [("c", 3.0), ("a", 1.0), ("b", 2.0)]:
        scheduler.schedule(key, t)

    assert drain(scheduler, now=10.0) == ["a", "b", "c"]
    assert len(scheduler) == 0


def test_fifo_for_equal_time() -> None:
    scheduler = Scheduler()
    for key in ["first", "second", "third"]:
        scheduler.schedule(key, 5.0)

    assert drain(scheduler, now=5.0) == ["first", "second", "third"]


def test_nothing_due_before_run_at() -> None:
    scheduler = Scheduler()
    scheduler.schedule("a", 5.0)

    assert scheduler.pop_due(4.99) is None
    assert scheduler.pop_due(5.0) == "a"
    assert scheduler.pop_due(5.0) is None


def test_tracks_live_keys() -> None:
    scheduler = Scheduler()
    scheduler.schedule("a", 5.0)

    assert "a" in scheduler
    assert scheduler.next_run_at("a") == 5.0
    assert scheduler.next_run_at("missing") is None
    scheduler.pop_due(5.0)
    assert "a" not in scheduler


def test_cancelled_key_is_not_popped() -> None:
    scheduler = Scheduler()
    scheduler.schedule("a", 1.0)
    scheduler.schedule("b", 2.0)

    assert scheduler.cancel("a") is True
    assert "a" not in scheduler
    assert drain(scheduler, now=10.0) == ["b"]


def test_cancel_unknown_key_returns_false() -> None:
    scheduler = Scheduler()
    assert scheduler.cancel("missing") is False
    scheduler.schedule("a", 1.0)
    scheduler.cancel("a")
    assert scheduler.cancel("a") is False


def test_cancel_is_lazy_and_garbage_is_dropped_on_surfacing() -> None:
    scheduler = Scheduler()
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
    scheduler = Scheduler()
    scheduler.schedule("a", 10.0)
    scheduler.schedule("a", 20.0)

    assert len(scheduler) == 1
    assert scheduler.next_run_at("a") == 20.0
    assert scheduler.pop_due(now=15.0) is None
    assert drain(scheduler, now=30.0) == ["a"]


def test_reschedule_to_earlier_time() -> None:
    scheduler = Scheduler()
    scheduler.schedule("a", 20.0)
    scheduler.schedule("a", 5.0)

    assert drain(scheduler, now=5.0) == ["a"]
    assert drain(scheduler, now=30.0) == []
