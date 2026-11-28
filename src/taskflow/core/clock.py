"""Production clock."""

from __future__ import annotations

import asyncio
import time


class RealClock:
    """Clock backed by ``time.monotonic()`` and ``time.time()``.

    Sleeping and measuring use the monotonic scale: the wall clock can jump backwards
    (NTP sync, manual change), and a scheduler sleeping on it would then fire late or
    twice, a duration measured on it could even come out negative. But monotonic
    values mean nothing after a restart, so whatever is stored uses ``wall()``.

    A wall-clock moment (a cron tick) becomes a monotonic deadline at the boundary:
    ``clock.now() + (target_wall - clock.wall())``.
    """

    def now(self) -> float:
        return time.monotonic()

    def wall(self) -> float:
        return time.time()

    async def sleep_until(self, t: float, wakeup: asyncio.Event) -> bool:
        # Checked before computing the delay so a wake-up that already happened wins
        # even when ``t`` is in the past: the caller must re-evaluate its state.
        if wakeup.is_set():
            return True
        delay = t - self.now()
        if delay <= 0:
            return False
        try:
            async with asyncio.timeout(delay):
                await wakeup.wait()
        except TimeoutError:
            return False
        return True
