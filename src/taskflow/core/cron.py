"""Cron expressions: our own parser and next-fire-time search (no croniter at run time).

Five fields, classic syntax::

    minute  hour  day-of-month  month  day-of-week
    0-59    0-23  1-31          1-12   0-6 (0 = Sunday)

Each field accepts ``*``, ``5``, ``1,15,30``, ``10-20``, ``*/15``, ``10-30/5`` and is
turned into a ``frozenset[int]`` once, at parse time. Matching a moment is then a few
set lookups.

The next fire time is found by *jumping* over fields from the largest to the smallest
(month -> day -> hour -> minute), not by stepping minute by minute: a wrong month skips
straight to the 1st of the next allowed month, a wrong hour to the next allowed hour.
``0 0 29 2 *`` ("Feb 29th") is found in a few dozen steps, not ~2 million minutes.

The search runs on the *naive local* time of the schedule's zone (what a person means
by "09:00"), and only the result is converted to UTC with ``zoneinfo``.
"""

from __future__ import annotations

from bisect import bisect_left
from collections.abc import Iterator
from dataclasses import dataclass
from datetime import datetime, timedelta
from zoneinfo import ZoneInfo

CRON_FIELDS = 5
SEARCH_YEARS = 5
"""How far ahead ``next_after`` looks before giving up."""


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

    def day_matches(self, moment: datetime) -> bool:
        """Whether the date of ``moment`` is allowed (month aside)."""
        # Python's weekday() has Monday = 0; cron has Sunday = 0.
        weekday_ok = (moment.weekday() + 1) % 7 in self.weekdays
        day_ok = moment.day in self.days
        if self.day_any or self.weekday_any:
            # One side is "*" (always true), so AND gives the other side's answer.
            return day_ok and weekday_ok
        return day_ok or weekday_ok

    def matches(self, moment: datetime) -> bool:
        """Whether ``moment`` (naive local time) fires, seconds ignored."""
        return (
            moment.month in self.months
            and self.day_matches(moment)
            and moment.hour in self.hours
            and moment.minute in self.minutes
        )


def next_after(expr: CronExpr, after: float, timezone: str) -> float | None:
    """The first fire time strictly after ``after`` (wall seconds), or ``None``.

    ``None`` only if nothing matches within ``SEARCH_YEARS`` — ``parse`` already
    rejects expressions that can never fire, so in practice this always finds one.

    DST, handled by ``zoneinfo`` when converting the local result:

    * a local time that does not exist (02:30 on spring-forward night) maps to the
      instant one offset later (03:30), so the run still happens that night;
    * a local time that occurs twice (fall-back night) fires on its first
      occurrence only (``fold=0``); the second one maps to an instant not after
      ``after`` and the search moves on.

    Complexity: each step either returns or moves a field to its next allowed value,
    so it is O(months + days + hours + minutes) per year searched — a few hundred
    steps at worst, typically a handful.
    """
    tz = ZoneInfo(timezone)
    start = datetime.fromtimestamp(after, tz).replace(tzinfo=None, second=0, microsecond=0)
    search_from = start + _MINUTE_STEP
    while True:
        candidate = _next_local(expr, search_from, start.year + SEARCH_YEARS)
        if candidate is None:
            return None
        fire_at = candidate.replace(tzinfo=tz).timestamp()
        if fire_at > after:
            return fire_at
        # Only on fall-back nights: ``after`` is in the repeated hour, and this local
        # time's first occurrence is already behind us.
        search_from = candidate + _MINUTE_STEP


_MINUTE_STEP = timedelta(minutes=1)


def fire_times(expr: CronExpr, after: float, timezone: str) -> Iterator[float]:
    """Every fire time strictly after ``after``, in order, computed lazily.

    A generator over ``next_after``: each value is found only when the caller asks for
    it, so the sequence is endless and costs nothing until consumed. Take what you need
    with ``itertools.islice`` or ``break``. It ends early only if ``next_after`` finds
    nothing within ``SEARCH_YEARS`` of the previous fire time.
    """
    while True:
        moment = next_after(expr, after, timezone)
        if moment is None:
            return
        yield moment
        after = moment


def _next_local(expr: CronExpr, t: datetime, last_year: int) -> datetime | None:
    """The first naive local time ``>= t`` that matches, searching up to ``last_year``.

    Each failed check moves ``t`` to the start of the next candidate unit of that
    field and resets the smaller fields, then starts over from the month: a jump in
    hours can cross midnight and change the day, so earlier checks must be redone.
    """
    while t.year <= last_year:
        if t.month not in expr.months:
            month = _next_value(expr.months, t.month + 1)
            year = t.year if month is not None else t.year + 1
            t = datetime(year, month or min(expr.months), 1)
            continue
        if not expr.day_matches(t):
            t = datetime(t.year, t.month, t.day) + timedelta(days=1)
            continue
        if t.hour not in expr.hours:
            hour = _next_value(expr.hours, t.hour + 1)
            day_start = datetime(t.year, t.month, t.day)
            t = day_start + (timedelta(hours=hour) if hour is not None else timedelta(days=1))
            continue
        if t.minute not in expr.minutes:
            minute = _next_value(expr.minutes, t.minute + 1)
            hour_start = t.replace(minute=0)
            t = hour_start + (
                timedelta(minutes=minute) if minute is not None else timedelta(hours=1)
            )
            continue
        return t
    return None


def _next_value(allowed: frozenset[int], at_least: int) -> int | None:
    """The smallest allowed value ``>= at_least``, or ``None`` if there is none.

    Sorting a set of at most 60 values per call is cheap enough; caching sorted
    tuples on ``CronExpr`` would save microseconds at the cost of a less obvious type.
    """
    ordered = sorted(allowed)
    i = bisect_left(ordered, at_least)
    return ordered[i] if i < len(ordered) else None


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
