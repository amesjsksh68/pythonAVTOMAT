import pytest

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


def test_duplicate_key_is_rejected() -> None:
    scheduler = Scheduler()
    scheduler.schedule("a", 5.0)
    with pytest.raises(ValueError, match="already scheduled"):
        scheduler.schedule("a", 6.0)
