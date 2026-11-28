"""Tick and deadline arithmetic on the wall scale."""

from datetime import UTC, datetime

import pytest

from taskflow.core.ticks import deadline_after, missed_ticks, next_tick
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


def test_once_fires_when_its_last_fire_was_before_the_moment() -> None:
    once = Schedule(kind="once", value="2027-01-15T09:00:00+00:00")
    moment = ts("2027-01-15T09:00:00+00:00")

    # A manual trigger earlier does not count as the once tick having fired.
    assert next_tick(once, after=moment - 10, previous=moment - 3600) == moment


def test_missed_interval_ticks_are_on_the_grid_of_the_last_fire() -> None:
    assert missed_ticks(interval(10), since=100.0, until=135.0, limit=10) == [110.0, 120.0, 130.0]
    assert missed_ticks(interval(10), since=100.0, until=109.0, limit=10) == []


def test_only_the_latest_missed_ticks_are_kept() -> None:
    assert missed_ticks(interval(10), since=0.0, until=1000.0, limit=3) == [980.0, 990.0, 1000.0]


def test_missed_cron_ticks() -> None:
    hourly = Schedule(kind="cron", value="0 * * * *")
    since, until = ts("2027-01-15T08:00:00+00:00"), ts("2027-01-15T11:30:00+00:00")

    assert missed_ticks(hourly, since=since, until=until, limit=10) == [
        ts("2027-01-15T09:00:00+00:00"),
        ts("2027-01-15T10:00:00+00:00"),
        ts("2027-01-15T11:00:00+00:00"),
    ]
    assert missed_ticks(hourly, since=since, until=until, limit=2) == [
        ts("2027-01-15T10:00:00+00:00"),
        ts("2027-01-15T11:00:00+00:00"),
    ]


def test_missed_once_tick_only_if_inside_the_window() -> None:
    once = Schedule(kind="once", value="2027-01-15T09:00:00+00:00")
    moment = ts("2027-01-15T09:00:00+00:00")

    assert missed_ticks(once, since=moment - 60, until=moment + 60, limit=10) == [moment]
    assert missed_ticks(once, since=moment, until=moment + 60, limit=10) == []  # fired
    assert missed_ticks(once, since=moment - 60, until=moment - 1, limit=10) == []  # ahead
