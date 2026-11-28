"""Test doubles for the core's ports."""

from __future__ import annotations

import asyncio
from typing import Any

# How many times ``advance`` yields to the event loop after waking sleepers. A woken
# sleeper needs a few hops (future -> asyncio.wait -> sleep_until -> caller -> the task
# it spawns) before the effects are visible; 20 is comfortably above that chain.
SETTLE_ROUNDS = 20


class FakeClock:
    """Manually driven clock: time moves only when a test calls ``advance``.

    Makes time-dependent tests instant and deterministic. Both scales move together:
    ``wall() == wall_offset + now()``. The default offset (a date in 2027) keeps the
    scales visibly different, so a test notices a monotonic value leaking where a
    wall one belongs.
    """

    def __init__(self, t: float = 0.0, wall_offset: float = 1_800_000_000.0) -> None:
        self._now = t
        self._wall_offset = wall_offset
        self._sleepers: list[tuple[float, asyncio.Future[None]]] = []

    def now(self) -> float:
        return self._now

    def wall(self) -> float:
        return self._wall_offset + self._now

    def shift_wall(self, dt: float) -> None:
        """Jump the wall clock by ``dt`` (either sign) without moving monotonic time.

        Simulates an NTP correction or a manual clock change.
        """
        self._wall_offset += dt

    @property
    def sleepers(self) -> int:
        """Number of coroutines currently blocked in ``sleep_until``."""
        return len(self._sleepers)

    async def sleep_until(self, t: float, wakeup: asyncio.Event) -> bool:
        # Same contract as RealClock: an already-set wakeup wins, a past deadline
        # returns at once. Never registering a sleeper with t <= now is also what
        # guarantees that ``advance`` makes progress on every step.
        if wakeup.is_set():
            return True
        if t <= self._now:
            return False

        deadline: asyncio.Future[None] = asyncio.get_running_loop().create_future()
        entry = (t, deadline)
        self._sleepers.append(entry)
        wake_task = asyncio.ensure_future(wakeup.wait())
        try:
            waiters: set[asyncio.Future[Any]] = {deadline, wake_task}
            done, _ = await asyncio.wait(waiters, return_when=asyncio.FIRST_COMPLETED)
        finally:
            wake_task.cancel()
            self._sleepers.remove(entry)
        # If both fired in the same step, report the wakeup: the caller re-evaluates
        # its state, which is always safe; the opposite could hide a new earlier event.
        return wake_task in done

    async def advance(self, dt: float) -> None:
        """Move time forward by ``dt``, stopping at every sleeper deadline on the way.

        Each sleeper therefore observes ``now() == its deadline``, exactly as with a
        real clock, and anything it schedules in between is honoured in order.
        """
        if dt < 0:
            raise ValueError("time cannot go backwards")
        target = self._now + dt
        while True:
            due = [t for t, _ in self._sleepers if t <= target]
            if not due:
                break
            self._now = min(due)
            for t, fut in self._sleepers:
                if t <= self._now and not fut.done():
                    fut.set_result(None)
            await self._settle()
        self._now = target
        await self._settle()

    @staticmethod
    async def _settle() -> None:
        for _ in range(SETTLE_ROUNDS):
            await asyncio.sleep(0)
