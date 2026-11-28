import asyncio
import time

from taskflow.core.clock import RealClock
from taskflow.core.ports import Clock

# Real time is involved here, so deadlines are short and assertions are one-sided
# (``>=``): a loaded CI machine may oversleep, but must never wake before the deadline.
DELAY = 0.05


def test_real_clock_satisfies_clock_port() -> None:
    # The real check is static: mypy rejects this assignment if RealClock drifts
    # away from the Clock protocol.
    clock: Clock = RealClock()
    assert isinstance(clock.now(), float)


def test_wall_is_unix_time() -> None:
    clock = RealClock()
    before = time.time()
    wall = clock.wall()
    assert before <= wall <= time.time()


def test_now_is_monotonic() -> None:
    clock = RealClock()
    first = clock.now()
    assert clock.now() >= first


async def test_sleep_until_reaches_deadline() -> None:
    clock = RealClock()
    start = time.monotonic()

    woke_early = await clock.sleep_until(clock.now() + DELAY, asyncio.Event())

    assert woke_early is False
    # loop timers may fire up to one clock tick early, hence the small tolerance
    assert time.monotonic() - start >= DELAY * 0.9


async def test_sleep_until_wakes_on_event() -> None:
    clock = RealClock()
    wakeup = asyncio.Event()
    asyncio.get_running_loop().call_later(DELAY, wakeup.set)
    start = time.monotonic()

    woke_early = await clock.sleep_until(clock.now() + 10.0, wakeup)

    assert woke_early is True
    assert time.monotonic() - start < 5.0


async def test_past_deadline_returns_immediately() -> None:
    clock = RealClock()
    assert await clock.sleep_until(clock.now() - 1.0, asyncio.Event()) is False


async def test_already_set_event_wins_over_past_deadline() -> None:
    clock = RealClock()
    wakeup = asyncio.Event()
    wakeup.set()
    assert await clock.sleep_until(clock.now() - 1.0, wakeup) is True
