"""When a root fires next, and when its run is due — computed in wall-clock time.

Schedules and deadlines are human, calendar notions ("every day at 09:30 in
Asia/Yekaterinburg"), so they are computed on the wall scale (UTC Unix seconds). The
coordinator converts the result to a monotonic deadline for the Scheduler at the last
moment: ``clock.now() + (wall_target - clock.wall())``.

"""

from __future__ import annotations

import math
from datetime import datetime, time, timedelta
from functools import lru_cache
from zoneinfo import ZoneInfo

from taskflow.core.cron import CronExpr, next_after, parse
from taskflow.models import Schedule


def next_tick(schedule: Schedule, *, after: float, previous: float | None) -> float | None:
    """The first tick strictly after ``after``, or ``None`` if there are no more.

    ``previous`` is the tick that just fired (``None`` when planning the first one).

    * ``once`` — its moment, if it is still ahead and has not fired yet. A moment
      already in the past is not run late (``catchup`` handling comes in stage 4).
    * ``interval`` — the first tick is ``after + step``; later ones stay on the grid
      ``previous + k·step``. If the process fell behind by several steps (a long
      pause), the missed ticks are skipped rather than fired in a burst.
    * ``cron`` — the next matching minute in the schedule's zone; like ``interval``,
      ticks missed during a pause are skipped.
    """
    if schedule.kind == "once":
        if previous is not None:
            return None
        moment = _parse_moment(schedule.value, schedule.timezone)
        return moment if moment > after else None
    if schedule.kind == "interval":
        step = float(schedule.value)
        if previous is None:
            return after + step
        steps = max(1, math.floor((after - previous) / step) + 1)
        return previous + steps * step
    return next_after(_cron(schedule.value), after, schedule.timezone)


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
