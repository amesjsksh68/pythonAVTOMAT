"""Tick and deadline arithmetic on the wall scale."""

from datetime import UTC, datetime

import pytest

from taskflow.core.ticks import deadline_after, next_tick
from taskflow.models import Schedule


def ts(iso: str) -> float:
    return datetime.fromisoformat(iso).timestamp()


def interval(seconds: int) -> Schedule:
    return Schedule(kind="interval", value=str(seconds))


def test_first_interval_tick_is_one_step_ahead() -> None:
    assert next_tick(interval(10), after=100.0, previous=None) == 110.0


@pytest.mark.parametrize(
    ("after", "expected"),
    [
        (100.0, 110.0),  # fired on time
        (103.0, 110.0),  # fired a bit late: stays on the grid
        (125.0, 130.0),  # fell behind two steps: missed ticks skipped
        (130.0, 140.0),  # exactly on a grid point: strictly after
        (90.0, 110.0),  # never earlier than one step after the previous tick
    ],
)
def test_interval_ticks_stay_on_the_grid(after: float, expected: float) -> None:
    assert next_tick(interval(10), after=after, previous=100.0) == expected


def test_once_fires_only_if_ahead_and_only_once() -> None:
    once = Schedule(kind="once", value="2027-01-15T09:00:00+00:00")
    moment = ts("2027-01-15T09:00:00+00:00")

    assert next_tick(once, after=moment - 1, previous=None) == moment
    assert next_tick(once, after=moment, previous=None) is None
    assert next_tick(once, after=moment - 1, previous=moment) is None


def test_naive_once_is_read_in_the_schedule_timezone() -> None:
    once = Schedule(kind="once", value="2027-01-15T09:00:00", timezone="Asia/Yekaterinburg")

    assert next_tick(once, after=0.0, previous=None) == ts("2027-01-15T09:00:00+05:00")


def test_cron_tick_is_the_next_match_in_the_schedule_zone() -> None:
    daily = Schedule(kind="cron", value="0 9 * * *", timezone="Asia/Yekaterinburg")
    after = ts("2027-01-15T09:00:00+05:00")

    assert next_tick(daily, after=after, previous=None) == ts("2027-01-16T09:00:00+05:00")
    # previous does not matter for cron: after a pause, missed ticks are skipped.
    assert next_tick(daily, after=after + 3 * 86400, previous=after) == ts(
        "2027-01-19T09:00:00+05:00"
    )


def test_deadline_later_today() -> None:
    start = ts("2027-01-15T09:00:00+05:00")

    due = deadline_after("09:30", "Asia/Yekaterinburg", start)

    assert due == ts("2027-01-15T09:30:00+05:00")


def test_deadline_already_passed_today_moves_to_tomorrow() -> None:
    start = ts("2027-01-15T23:50:00+00:00")

    assert deadline_after("00:30", "UTC", start) == ts("2027-01-16T00:30:00+00:00")


def test_deadline_equal_to_start_is_now() -> None:
    start = datetime(2027, 1, 15, 9, 30, tzinfo=UTC).timestamp()

    assert deadline_after("09:30", "UTC", start) == start


def test_deadline_across_a_dst_switch() -> None:
    # Europe/Berlin moves 02:00 -> 03:00 on 2027-03-28: that day is 23 hours long.
    start = ts("2027-03-27T23:00:00+01:00")

    assert deadline_after("09:30", "Europe/Berlin", start) == ts("2027-03-28T09:30:00+02:00")
