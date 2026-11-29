"""Properties of the cron search on random expressions (PLAN.md, stage 6).

For any valid expression and any moment, the next fire time is strictly later, falls on
a whole minute, and satisfies the expression. Minimality (nothing earlier was skipped)
is cross-checked against croniter, a dev-only dependency.

Only zones without daylight saving time: on a spring-forward night a missing local
02:30 deliberately fires at 03:30 (see ``next_after``), which does not "satisfy" the
expression by definition. That rule has its own table tests in tests/unit/cron.
"""

from __future__ import annotations

from datetime import UTC, datetime
from zoneinfo import ZoneInfo

from croniter import croniter
from hypothesis import assume, given
from hypothesis import strategies as st

from taskflow.core.cron import CronError, CronExpr, next_after, parse

FIELDS = [(0, 59), (0, 23), (1, 31), (1, 12), (0, 6)]
ZONES = ["UTC", "Asia/Yekaterinburg", "Asia/Kolkata"]  # +00:00, +05:00, +05:30; no DST
START = datetime(2015, 1, 1, tzinfo=UTC).timestamp()
END = datetime(2035, 1, 1, tzinfo=UTC).timestamp()


@st.composite
def field(draw: st.DrawFn, low: int, high: int) -> str:
    """One cron field in any of the supported forms."""
    value = st.integers(low, high)
    step = st.integers(1, high - low + 1)
    kind = draw(st.sampled_from(["any", "any_step", "value", "list", "range", "range_step"]))
    if kind == "any":
        return "*"
    if kind == "any_step":
        return f"*/{draw(step)}"
    if kind == "value":
        return str(draw(value))
    if kind == "list":
        return ",".join(map(str, draw(st.lists(value, min_size=2, max_size=4, unique=True))))
    a, b = sorted(draw(st.tuples(value, value)))
    return f"{a}-{b}" if kind == "range" else f"{a}-{b}/{draw(step)}"


expressions = st.tuples(*(field(low, high) for low, high in FIELDS)).map(" ".join)


def parsed(text: str) -> CronExpr:
    try:
        return parse(text)
    except CronError:
        # Only "can never fire" is rejected for a well-formed field, e.g. "0 0 31 2 *".
        assume(False)
        raise  # unreachable: assume(False) aborts the example


@given(expressions, st.floats(START, END), st.sampled_from(ZONES))
def test_next_fire_is_later_on_a_whole_minute_and_matches(text: str, after: float, tz: str):
    expr = parsed(text)

    fire_at = next_after(expr, after, tz)

    assert fire_at is not None  # parse() rejects whatever can never fire
    assert fire_at > after
    local = datetime.fromtimestamp(fire_at, ZoneInfo(tz))
    assert local.second == 0
    assert local.microsecond == 0
    assert expr.matches(local.replace(tzinfo=None)), f"{text!r} does not match {local}"


def for_croniter(text: str) -> str:
    """The same expression, spelled so that croniter reads it the way we do.

    Two rewrites, neither changes which minutes are allowed:

    * ``a-a`` / ``a-a/s`` -> ``a``. croniter 7 treats a one-value range almost like
      ``*``: ``* * * * 0-0`` fires on a Thursday. That is a croniter bug.
    * ``*/s`` -> ``low-high/s``. A semantic difference, not a bug: like Vixie cron,
      croniter counts any field *starting* with ``*`` as unrestricted for the
      day-of-month / day-of-week OR rule, so ``* * */2 * 1`` means "Mondays" there.
      We count only a bare ``*`` (see ``CronExpr``), so it means "odd days or
      Mondays". The explicit range makes croniter apply the OR rule too.
    """
    fields = []
    for item_list, (low, high) in zip(text.split(), FIELDS, strict=True):
        items = []
        for item in item_list.split(","):
            span, slash, step = item.partition("/")
            a, dash, b = span.partition("-")
            if dash and a == b:
                items.append(a)
            elif span == "*" and slash:
                items.append(f"{low}-{high}/{step}")
            else:
                items.append(item)
        fields.append(",".join(items))
    return " ".join(fields)


@given(expressions, st.floats(START, END), st.sampled_from(ZONES))
def test_next_fire_is_the_earliest_one(text: str, after: float, tz: str):
    expr = parsed(text)

    fire_at = next_after(expr, after, tz)

    start = datetime.fromtimestamp(after, ZoneInfo(tz))
    assert fire_at == croniter(for_croniter(text), start).get_next(float)
