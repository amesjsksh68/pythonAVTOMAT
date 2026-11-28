"""Scheduler demo: five keys with different intervals on the real clock.

Run:  uv run python examples/scheduler_demo.py [seconds]

Each line shows when a key fired relative to start and how late it was against its
planned moment. Lag is bounded by the OS timer resolution — about 1 ms on Linux, up
to ~16 ms on Windows (15.6 ms default timer tick) — and must not grow over time:
every tick is planned from the previous *planned* moment, not from ``now()``, so
scheduling overhead does not accumulate into drift.

Keys due at the same moment fire FIFO by when they were scheduled (heap ``seq``).
"""

from __future__ import annotations

import asyncio
import contextlib
import sys

from taskflow.core.clock import RealClock
from taskflow.core.scheduler import Scheduler

INTERVALS = {
    "heartbeat": 0.5,
    "metrics": 0.7,
    "cleanup": 1.1,
    "report": 1.5,
    "backup": 2.0,
}
DEFAULT_DURATION = 6.0


async def main(duration: float) -> None:
    clock = RealClock()
    start = clock.now()
    planned: dict[str, float] = {}

    async def on_due(key: str) -> None:
        now = clock.now()
        lag_ms = (now - planned[key]) * 1000
        print(f"{now - start:7.3f}s  {key:<10} (every {INTERVALS[key]}s)  lag {lag_ms:5.2f} ms")
        planned[key] += INTERVALS[key]
        scheduler.schedule(key, planned[key])

    scheduler = Scheduler(clock, on_due)
    for key, interval in INTERVALS.items():
        planned[key] = start + interval
        scheduler.schedule(key, planned[key])

    loop_task = asyncio.create_task(scheduler.run())
    await asyncio.sleep(duration)
    loop_task.cancel()
    with contextlib.suppress(asyncio.CancelledError):
        await loop_task
    print(f"stopped after {duration}s; {len(scheduler)} keys still scheduled")


if __name__ == "__main__":
    asyncio.run(main(float(sys.argv[1]) if len(sys.argv) > 1 else DEFAULT_DURATION))
