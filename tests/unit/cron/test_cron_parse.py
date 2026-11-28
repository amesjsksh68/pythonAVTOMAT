"""Cron field parsing: every supported form, and every malformed one rejected."""

from __future__ import annotations

import pytest

from taskflow.core.cron import CronError, parse


@pytest.mark.parametrize(
    ("minute_field", "expected"),
    [
        ("5", {5}),
        ("1,15,30", {1, 15, 30}),
        ("10-13", {10, 11, 12, 13}),
        ("*/15", {0, 15, 30, 45}),
        ("10-30/5", {10, 15, 20, 25, 30}),
        ("0-4,58", {0, 1, 2, 3, 4, 58}),
        ("1,1,1", {1}),
    ],
)
def test_minute_field_forms(minute_field: str, expected: set[int]) -> None:
    assert parse(f"{minute_field} * * * *").minutes == expected


def test_star_expands_to_the_whole_range_of_each_field() -> None:
    expr = parse("* * * * *")

    assert expr.minutes == set(range(60))
    assert expr.hours == set(range(24))
    assert expr.days == set(range(1, 32))
    assert expr.months == set(range(1, 13))
    assert expr.weekdays == set(range(7))
    assert expr.day_any
    assert expr.weekday_any


def test_only_a_bare_star_leaves_a_day_field_unrestricted() -> None:
    expr = parse("0 0 */2 * 1-5")

    assert not expr.day_any
    assert not expr.weekday_any


@pytest.mark.parametrize(
    ("expr", "message"),
    [
        ("* * * *", "5 fields"),
        ("* * * * * *", "5 fields"),
        ("60 * * * *", "outside 0-59"),
        ("* 24 * * *", "outside 0-23"),
        ("* * 0 * *", "outside 1-31"),
        ("* * * 13 *", "outside 1-12"),
        ("* * * * 7", "outside 0-6"),
        ("20-10 * * * *", "start is after its end"),
        ("*/0 * * * *", "step must be >= 1"),
        ("5/15 * * * *", "a step needs"),
        ("a * * * *", "must be a number"),
        ("+5 * * * *", "must be a number"),
        ("1,,2 * * * *", "must be a number"),
        ("-5 * * * *", "must be a number"),
        ("*/x * * * *", "must be a number"),
    ],
)
def test_malformed_expressions_are_rejected(expr: str, message: str) -> None:
    with pytest.raises(CronError, match=message):
        parse(expr)


@pytest.mark.parametrize("expr", ["0 0 30 2 *", "0 0 31 2 *", "0 0 31 4,6,9,11 *"])
def test_days_that_never_exist_are_rejected(expr: str) -> None:
    with pytest.raises(CronError, match="never fire"):
        parse(expr)


@pytest.mark.parametrize(
    "expr",
    [
        "0 0 29 2 *",  # leap years
        "0 0 30 2 1",  # Feb 30 never comes, but every Monday does (OR rule)
        "0 0 31 2,3 *",  # March 31st
    ],
)
def test_rare_but_possible_days_are_accepted(expr: str) -> None:
    parse(expr)


def test_cron_error_is_a_value_error() -> None:
    # pydantic validators turn ValueError into a 422; anything else would be a 500.
    assert issubclass(CronError, ValueError)
