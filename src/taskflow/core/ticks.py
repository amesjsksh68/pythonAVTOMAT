"""When a root fires next, and when its run is due — computed in wall-clock time.

Schedules and deadlines are human, calendar notions ("every day at 09:30 in
Asia/Yekaterinburg"), so they are computed on the wall scale (UTC Unix seconds). The
coordinator converts the result to a monotonic deadline for the Scheduler at the last
moment: ``clock.now() + (wall_target - clock.wall())``.

"""

from __future__ import annotations

import math
from collections import deque
from datetime import datetime, time, timedelta
from functools import lru_cache
from zoneinfo import ZoneInfo

from taskflow.core.cron import CronExpr, next_after, parse
from taskflow.models import Schedule


def next_tick(schedule: Schedule, *, after: float, previous: float | None) -> float | None:
    """The first tick strictly after ``after``, or ``None`` if there are no more.

    ``previous`` is the last moment the root fired (``None`` if it never did).

    * ``once`` — its moment, if it is still ahead and has not fired yet (it fired if
      ``previous`` is at or after it). A moment already in the past is not run late
      here; ``missed_ticks`` reports it for ``catchup``.
    * ``interval`` — the first tick is ``after + step``; later ones stay on the grid
      ``previous + k·step``. If the process fell behind by several steps (a long
      pause), the missed ticks are skipped rather than fired in a burst.
    * ``cron`` — the next matching minute in the schedule's zone; like ``interval``,
      ticks missed during a pause are skipped.
    """
    if schedule.kind == "once":
        moment = _parse_moment(schedule.value, schedule.timezone)
        fired = previous is not None and previous >= moment
        return moment if moment > after and not fired else None
    if schedule.kind == "interval":
        step = float(schedule.value)
        if previous is None:
            return after + step
        steps = max(1, math.floor((after - previous) / step) + 1)
        return previous + steps * step
    return next_after(_cron(schedule.value), after, schedule.timezone)


def missed_ticks(schedule: Schedule, *, since: float, until: float, limit: int) -> list[float]:
    """Ticks in ``(since, until]``, oldest first, keeping only the latest ``limit``.

    ``since`` is the last moment the root fired: the service was down from then on.
    For ``interval`` the ticks are on the grid ``since + k·step`` and are computed
    directly, O(limit). ``cron`` is walked tick by tick, O(missed): a per-minute cron
    down for a week is ~10k steps of a few microseconds each.
    """
    if schedule.kind == "interval":
        step = float(schedule.value)
        count = math.floor((until - since) / step)
        return [since + k * step for k in range(max(1, count - limit + 1), count + 1)]
    found: deque[float] = deque(maxlen=limit)
    tick = next_tick(schedule, after=since, previous=None)
    while tick is not None and tick <= until:
        found.append(tick)
        tick = next_tick(schedule, after=tick, previous=tick)
    return list(found)


def deadline_after(hhmm: str, timezone: str, start: float) -> float:
    """The first ``HH:MM`` in ``timezone`` at or after ``start`` (wall seconds).

    A run starting at 09:00 with deadline "09:30" is due today at 09:30; one starting
    at 23:50 with deadline "00:30" is due tomorrow. Dates are combined in the zone, so
    a day with a DST switch is still handled by ``zoneinfo``.
    """
    tz = ZoneInfo(timezone)
    hour, minute = map(int, hhmm.split(":"))
    local_start = datetime.fromtimestamp(start, tz)
    due = datetime.combine(local_start.date(), time(hour, minute), tzinfo=tz)
    if due.timestamp() < start:
        due = datetime.combine(local_start.date() + timedelta(days=1), time(hour, minute), tz)
    return due.timestamp()


@lru_cache(maxsize=256)
def _cron(expr: str) -> CronExpr:
    """Parsed once per distinct expression: every tick of a root re-plans the next one."""
    return parse(expr)


def _parse_moment(value: str, timezone: str) -> float:
    """ISO 8601 to wall seconds; a naive value is read in the schedule's zone."""
    moment = datetime.fromisoformat(value)
    if moment.tzinfo is None:
        moment = moment.replace(tzinfo=ZoneInfo(timezone))
    return moment.timestamp()
