"""Next cron fire time, cross-checked against croniter (a dev-only dependency)."""

from __future__ import annotations

from datetime import datetime
from itertools import islice, pairwise
from zoneinfo import ZoneInfo

import pytest
from croniter import croniter

from taskflow.core.cron import CronExpr, fire_times, next_after, parse


def ts(iso: str) -> float:
    return datetime.fromisoformat(iso).timestamp()


def iso(wall: float | None, tz: str = "UTC") -> str | None:
    return None if wall is None else datetime.fromtimestamp(wall, ZoneInfo(tz)).isoformat()


def reference(expr: str, after: float, tz: str) -> float:
    start = datetime.fromtimestamp(after, ZoneInfo(tz))
    result: float = croniter(expr, start).get_next(float)
    return result


EXPRESSIONS = [
    "* * * * *",
    "0 9 * * *",
    "*/15 * * * *",
    "10-30/5 8-18 * * 1-5",
    "0 0 1 * *",
    "0 0 31 * *",
    "30 23 28-31 * *",
    "0 12 * 2 *",
    "0 0 29 2 *",
    "0 0 13 * 5",
    "5 4 * * 0",
    "0 9,17 1,15 * *",
    "59 23 31 12 *",
    "0 0 1 1 *",
    "7 3 */10 3-9/2 *",
]
STARTS = [
    "2027-01-15T08:59:30+00:00",
    "2027-01-31T23:59:00+00:00",
    "2027-02-28T12:00:00+00:00",
    "2027-12-31T23:59:59+00:00",
    "2028-02-28T23:59:00+00:00",
]


@pytest.mark.parametrize("expr", EXPRESSIONS)
@pytest.mark.parametrize("start", STARTS)
def test_matches_croniter(expr: str, start: str) -> None:
    after = ts(start)

    assert iso(next_after(parse(expr), after, "UTC")) == iso(reference(expr, after, "UTC"))


@pytest.mark.parametrize("expr", ["0 9 * * *", "30 2 * * *", "0 0 * * 1"])
def test_matches_croniter_in_a_zone(expr: str) -> None:
    after = ts("2027-06-10T22:00:00+00:00")
    tz = "Asia/Yekaterinburg"

    assert iso(next_after(parse(expr), after, tz), tz) == iso(reference(expr, after, tz), tz)


def test_a_chain_of_fire_times_matches_croniter() -> None:
    expr = "*/20 9-10 * * 1-5"
    ours, theirs = ts("2027-01-15T10:30:00+00:00"), ts("2027-01-15T10:30:00+00:00")
    for _ in range(20):
        ours_next = next_after(parse(expr), ours, "UTC")
        assert ours_next is not None
        ours, theirs = ours_next, reference(expr, theirs, "UTC")
        assert ours == theirs


def test_result_is_strictly_after_even_on_an_exact_match() -> None:
    at_nine = ts("2027-01-15T09:00:00+00:00")

    assert next_after(parse("0 9 * * *"), at_nine, "UTC") == ts("2027-01-16T09:00:00+00:00")


def test_31st_skips_the_months_without_one() -> None:
    moments = fire_times(parse("0 0 31 * *"), ts("2027-01-31T00:00:00+00:00"), "UTC")
    found = [iso(moment) for moment in islice(moments, 4)]

    assert found == [
        "2027-03-31T00:00:00+00:00",
        "2027-05-31T00:00:00+00:00",
        "2027-07-31T00:00:00+00:00",
        "2027-08-31T00:00:00+00:00",
    ]


def test_both_day_fields_restricted_fire_on_either() -> None:
    # 13th of the month OR a Friday. 2027-08-06 is a Friday; 2027-08-13 is both.
    moments = fire_times(parse("0 0 13 * 5"), ts("2027-08-01T00:00:00+00:00"), "UTC")
    found = [
        datetime.fromtimestamp(moment, ZoneInfo("UTC")).date().isoformat()
        for moment in islice(moments, 4)
    ]

    assert found == ["2027-08-06", "2027-08-13", "2027-08-20", "2027-08-27"]


def test_one_restricted_day_field_alone_decides() -> None:
    # Day-of-week "*" must not turn "the 13th" into "the 13th or any day".
    assert iso(next_after(parse("0 0 13 * *"), ts("2027-08-01T00:00:00+00:00"), "UTC")) == (
        "2027-08-13T00:00:00+00:00"
    )
    # Day-of-month "*" must not turn "Fridays" into "every day".
    assert iso(next_after(parse("0 0 * * 5"), ts("2027-08-01T00:00:00+00:00"), "UTC")) == (
        "2027-08-06T00:00:00+00:00"
    )


def test_february_29th_waits_for_a_leap_year() -> None:
    after = ts("2027-03-01T00:00:00+00:00")

    assert iso(next_after(parse("0 0 29 2 *"), after, "UTC")) == "2028-02-29T00:00:00+00:00"


def test_local_time_in_a_zone() -> None:
    # 09:00 in Yekaterinburg (UTC+5) is 04:00 UTC.
    after = ts("2027-01-15T05:00:00+00:00")

    assert next_after(parse("0 9 * * *"), after, "Asia/Yekaterinburg") == ts(
        "2027-01-16T09:00:00+05:00"
    )


def test_nonexistent_local_time_runs_one_offset_later() -> None:
    # Berlin skips 02:00-03:00 on 2027-03-28; "02:30" that night becomes 03:30 CEST.
    after = ts("2027-03-28T00:00:00+01:00")

    assert next_after(parse("30 2 * * *"), after, "Europe/Berlin") == ts(
        "2027-03-28T03:30:00+02:00"
    )


def test_repeated_local_time_fires_once() -> None:
    # Berlin repeats 02:00-03:00 on 2027-10-31. "02:30" fires at the first one only.
    expr = parse("30 2 * * *")
    first = next_after(expr, ts("2027-10-31T00:00:00+02:00"), "Europe/Berlin")
    assert first == ts("2027-10-31T02:30:00+02:00")

    second = next_after(expr, first, "Europe/Berlin")

    assert second == ts("2027-11-01T02:30:00+01:00")


def test_fire_times_inside_the_repeated_hour_keep_moving_forward() -> None:
    # Every 20 minutes through the fall-back night: never a time <= the previous one.
    after = ts("2027-10-31T01:50:00+02:00")
    moments = [after, *islice(fire_times(parse("*/20 * * * *"), after, "Europe/Berlin"), 8)]

    assert all(earlier < later for earlier, later in pairwise(moments))


def test_matches_agrees_with_the_search() -> None:
    expr = parse("10-30/5 8-18 * * 1-5")
    moment = next_after(expr, ts("2027-01-15T18:31:00+00:00"), "UTC")
    assert moment is not None

    local = datetime.fromtimestamp(moment, ZoneInfo("UTC")).replace(tzinfo=None)

    assert expr.matches(local)
    assert not expr.matches(local.replace(minute=local.minute + 1))


def test_inside_the_repeated_hour_its_second_occurrence_is_skipped() -> None:
    # 02:10 CET is the second pass through 02:00-03:00. 02:20 and 02:40 already fired
    # during the first pass (CEST), so the next run is 03:00 CET.
    after = ts("2027-10-31T02:10:00+01:00")

    assert next_after(parse("*/20 * * * *"), after, "Europe/Berlin") == ts(
        "2027-10-31T03:00:00+01:00"
    )


def test_search_gives_up_after_the_horizon() -> None:
    # parse() would reject February 31st; built by hand to exercise the guard.
    impossible = CronExpr(
        minutes=frozenset({0}),
        hours=frozenset({0}),
        days=frozenset({31}),
        months=frozenset({2}),
        weekdays=frozenset(range(7)),
        day_any=False,
        weekday_any=True,
    )

    assert next_after(impossible, ts("2027-01-01T00:00:00+00:00"), "UTC") is None


def test_fire_times_is_lazy_and_endless() -> None:
    # Every minute, forever: only the values actually taken are computed.
    after = ts("2027-01-15T10:00:00+00:00")
    moments = fire_times(parse("* * * * *"), after, "UTC")

    assert next(moments) == after + 60
    assert next(moments) == after + 120
    assert list(islice(moments, 3)) == [after + 180, after + 240, after + 300]


def test_fire_times_ends_when_nothing_matches() -> None:
    # February 31st, built by hand as above: the generator stops instead of yielding None.
    impossible = CronExpr(
        minutes=frozenset({0}),
        hours=frozenset({0}),
        days=frozenset({31}),
        months=frozenset({2}),
        weekdays=frozenset(range(7)),
        day_any=False,
        weekday_any=True,
    )

    assert list(fire_times(impossible, ts("2027-01-01T00:00:00+00:00"), "UTC")) == []
