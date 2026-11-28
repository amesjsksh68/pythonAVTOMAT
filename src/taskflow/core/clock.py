"""Production clock."""

from __future__ import annotations

import asyncio
import time


class RealClock:
    """Clock backed by ``time.monotonic()``.

    Monotonic rather than ``time.time()``: the wall clock can jump backwards (NTP sync,
    manual change, DST bugs), and a scheduler sleeping on it would then fire late or
    twice. Wall-clock moments (cron) are converted at the boundary as
    "now on the wall -> target on the wall" deltas added to ``now()``.
    """

    def now(self) -> float:
        return time.monotonic()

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
