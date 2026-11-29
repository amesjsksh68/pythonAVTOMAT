"""The scheduler fires exactly the keys that were not cancelled, in time order.

Random sequences of schedule / cancel / advance go through the real ``Scheduler.run``
loop on a ``FakeClock`` and are replayed against a reference model: a plain dict of
live keys. A tiny ``compact_min_garbage`` makes compaction fire during the sequences
too, so it is covered by the same property (PLAN.md, stage 6).
"""

from __future__ import annotations

import asyncio
import contextlib
from dataclasses import dataclass

from hypothesis import given
from hypothesis import strategies as st

from taskflow.core.scheduler import Scheduler
from tests.fakes import FakeClock

KEYS = [f"k{i}" for i in range(10)]
"""Few enough that reschedules and cancels of one key are frequent, many enough for ties:
with fewer than ~8 equal entries heapq tends to keep insertion order by accident, and a
broken tie-breaker would go unnoticed."""


@dataclass(frozen=True)
class Schedule:
    key: str
    run_at: float


@dataclass(frozen=True)
class Cancel:
    key: str


@dataclass(frozen=True)
class Advance:
    dt: float


Op = Schedule | Cancel | Advance

ops = st.lists(
    st.one_of(
        # Integer times: many exact ties, which is where FIFO order matters.
        st.builds(Schedule, st.sampled_from(KEYS), st.integers(0, 12).map(float)),
        st.builds(Cancel, st.sampled_from(KEYS)),
        st.builds(Advance, st.integers(0, 8).map(float)),
    ),
    max_size=80,
)


def with_yields(script: list[Op]) -> list[Op]:
    """The script as the loop sees it: control returns to it after every call.

    In the service the loop always runs between two API calls (each is its own
    request), so a key booked in the past fires before anything else can cancel it.
    ``Advance(0)`` is that hand-over; the final long advance drains everything.
    """
    steps: list[Op] = []
    for op in script:
        steps += [op, Advance(0.0)]
    return [Advance(0.0), *steps, Advance(1_000.0)]


def expected_firings(script: list[Op]) -> list[tuple[str, float]]:
    """Reference model: ``(key, fire time)`` the scheduler must produce."""
    live: dict[str, tuple[float, int]] = {}  # key -> (run_at, seq)
    seq = 0
    now = 0.0
    fired: list[tuple[str, float]] = []
    for op in with_yields(script):
        match op:
            case Schedule(key, run_at):
                live[key] = (run_at, seq)
                seq += 1
            case Cancel(key):
                live.pop(key, None)
            case Advance(dt):
                target = now + dt
                due = sorted((v, k) for k, v in live.items() if v[0] <= target)
                for (run_at, _), key in due:
                    # A key booked in the past fires at once, at the current time.
                    fired.append((key, max(run_at, now)))
                    del live[key]
                now = target
    return fired


async def actual_firings(script: list[Op], compact_min_garbage: int) -> list[tuple[str, float]]:
    clock = FakeClock()
    fired: list[tuple[str, float]] = []

    async def on_due(key: str) -> None:
        fired.append((key, clock.now()))

    scheduler = Scheduler(clock, on_due, compact_min_garbage=compact_min_garbage)
    loop = asyncio.create_task(scheduler.run())
    for op in with_yields(script):
        match op:
            case Schedule(key, run_at):
                scheduler.schedule(key, run_at)
            case Cancel(key):
                scheduler.cancel(key)
            case Advance(dt):
                await clock.advance(dt)
    loop.cancel()
    with contextlib.suppress(asyncio.CancelledError):
        await loop
    assert len(scheduler) == 0
    return fired


@given(ops, st.integers(0, 3))
def test_fires_exactly_the_live_keys_in_time_then_fifo_order(
    script: list[Op], compact_min_garbage: int
):
    actual = asyncio.run(actual_firings(script, compact_min_garbage))

    assert actual == expected_firings(script)
