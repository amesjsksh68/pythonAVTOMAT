"""Cron expressions: our own parser and next-fire-time search (no croniter at run time).

Five fields, classic syntax::

    minute  hour  day-of-month  month  day-of-week
    0-59    0-23  1-31          1-12   0-6 (0 = Sunday)

Each field accepts ``*``, ``5``, ``1,15,30``, ``10-20``, ``*/15``, ``10-30/5`` and is
turned into a ``frozenset[int]`` once, at parse time. Matching a moment is then a few
set lookups.
"""

from __future__ import annotations

from dataclasses import dataclass

CRON_FIELDS = 5


class CronError(ValueError):
    """A malformed or impossible cron expression.

    A ``ValueError`` on purpose: pydantic validators turn it into an ordinary
    validation error, so a bad expression is a 422 at registration, not a crash later.
    """


@dataclass(frozen=True, slots=True)
class _Field:
    name: str
    low: int
    high: int


_MINUTE = _Field("minute", 0, 59)
_HOUR = _Field("hour", 0, 23)
_DAY = _Field("day of month", 1, 31)
_MONTH = _Field("month", 1, 12)
_WEEKDAY = _Field("day of week", 0, 6)

# The longest each month can be. February counts as 29: "0 0 29 2 *" is possible
# (in leap years), only "30 2" and "31 2" are not.
_MAX_DAYS = {1: 31, 2: 29, 3: 31, 4: 30, 5: 31, 6: 30, 7: 31, 8: 31, 9: 30, 10: 31, 11: 30, 12: 31}


@dataclass(frozen=True, slots=True)
class CronExpr:
    """A parsed expression: the allowed values of every field.

    ``day_any`` / ``weekday_any`` record whether the field was a bare ``*``. They are
    needed for the classic day rule: when *both* day fields are restricted, a day
    matches if *either* matches (``0 0 13 * 5`` = every 13th *and* every Friday).
    Only a bare ``*`` counts as unrestricted; ``*/2`` is a restriction.
    """

    minutes: frozenset[int]
    hours: frozenset[int]
    days: frozenset[int]
    months: frozenset[int]
    weekdays: frozenset[int]
    day_any: bool
    weekday_any: bool


def parse(expr: str) -> CronExpr:
    """Parse a 5-field expression; ``CronError`` if it is malformed or can never fire.

    "Never fires" is checked structurally, without searching: with the day-of-week
    field a bare ``*``, some allowed day of month must exist in some allowed month
    (``0 0 30 2 *`` — February 30th — is rejected). If day-of-week is restricted, the
    OR rule means some weekday always comes, so the expression is possible.
    """
    parts = expr.split()
    if len(parts) != CRON_FIELDS:
        raise CronError(f"cron needs {CRON_FIELDS} fields, got {len(parts)}: {expr!r}")
    minute, hour, day, month, weekday = parts
    parsed = CronExpr(
        minutes=_parse_field(minute, _MINUTE),
        hours=_parse_field(hour, _HOUR),
        days=_parse_field(day, _DAY),
        months=_parse_field(month, _MONTH),
        weekdays=_parse_field(weekday, _WEEKDAY),
        day_any=day == "*",
        weekday_any=weekday == "*",
    )
    if parsed.weekday_any and not any(min(parsed.days) <= _MAX_DAYS[m] for m in parsed.months):
        raise CronError(f"cron expression can never fire (no such day in those months): {expr!r}")
    return parsed


def _parse_field(text: str, spec: _Field) -> frozenset[int]:
    """One field: comma-separated items, each ``*`` | ``a`` | ``a-b``, optionally ``/step``."""
    values: set[int] = set()
    for item in text.split(","):
        values.update(_parse_item(item, spec))
    return frozenset(values)


def _parse_item(item: str, spec: _Field) -> range:
    base, slash, step_text = item.partition("/")
    step = _number(step_text, spec, "step") if slash else 1
    if step < 1:
        raise CronError(f"{spec.name}: step must be >= 1, got {item!r}")
    if base == "*":
        low, high = spec.low, spec.high
    elif "-" in base:
        low_text, _, high_text = base.partition("-")
        low, high = _number(low_text, spec, "value"), _number(high_text, spec, "value")
        if low > high:
            raise CronError(f"{spec.name}: range start is after its end in {item!r}")
    elif slash:
        # "5/15" means "from 5 to the end" in some crons and is an error in others;
        # refusing it keeps one meaning for every accepted expression.
        raise CronError(f"{spec.name}: a step needs '*' or a range before it, got {item!r}")
    else:
        low = high = _number(base, spec, "value")
    for value in (low, high):
        if not spec.low <= value <= spec.high:
            raise CronError(f"{spec.name}: {value} is outside {spec.low}-{spec.high}")
    return range(low, high + 1, step)


def _number(text: str, spec: _Field, what: str) -> int:
    # isdigit, not int(): int() also accepts "+5", " 5" and non-ASCII digits.
    if not (text.isascii() and text.isdigit()):
        raise CronError(f"{spec.name}: {what} must be a number, got {text!r}")
    return int(text)
