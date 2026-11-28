import asyncio

import pytest

from taskflow.core.ports import Clock
from tests.fakes import FakeClock


def test_fake_clock_satisfies_clock_port() -> None:
    clock: Clock = FakeClock(5.0)
    assert clock.now() == 5.0


async def test_advance_moves_time() -> None:
    clock = FakeClock()
    await clock.advance(2.5)
    assert clock.now() == 2.5


async def test_wall_moves_with_now() -> None:
    clock = FakeClock(t=10.0, wall_offset=1_000.0)
    assert clock.wall() == 1_010.0

    await clock.advance(5.0)

    assert (clock.now(), clock.wall()) == (15.0, 1_015.0)


def test_default_wall_offset_separates_the_scales() -> None:
    clock = FakeClock()
    assert clock.wall() - clock.now() == 1_800_000_000.0


def test_shift_wall_moves_only_the_wall_clock() -> None:
    clock = FakeClock(t=10.0, wall_offset=1_000.0)

    clock.shift_wall(-3_600.0)

    assert (clock.now(), clock.wall()) == (10.0, 1_010.0 - 3_600.0)


async def test_advance_rejects_negative_delta() -> None:
    with pytest.raises(ValueError, match="backwards"):
        await FakeClock().advance(-1)


async def test_sleeper_wakes_at_its_deadline_not_at_the_target() -> None:
    clock = FakeClock()
    woke_at: list[float] = []

    async def sleeper(t: float) -> None:
        assert await clock.sleep_until(t, asyncio.Event()) is False
        woke_at.append(clock.now())

    tasks = [asyncio.create_task(sleeper(t)) for t in (3.0, 1.0, 2.0)]
    await asyncio.sleep(0)
    await clock.advance(10)

    assert woke_at == [1.0, 2.0, 3.0]
    assert clock.now() == 10
    await asyncio.gather(*tasks)


async def test_sleeper_does_not_wake_before_deadline() -> None:
    clock = FakeClock()
    task = asyncio.create_task(clock.sleep_until(5.0, asyncio.Event()))
    await asyncio.sleep(0)

    await clock.advance(4.9)
    assert not task.done()
    assert clock.sleepers == 1

    await clock.advance(0.1)
    assert task.done()
    assert task.result() is False
    assert clock.sleepers == 0


async def test_wakeup_interrupts_sleep() -> None:
    clock = FakeClock()
    wakeup = asyncio.Event()
    task = asyncio.create_task(clock.sleep_until(100.0, wakeup))
    await asyncio.sleep(0)

    wakeup.set()
    assert await task is True
    assert clock.sleepers == 0


async def test_already_set_wakeup_returns_immediately() -> None:
    wakeup = asyncio.Event()
    wakeup.set()
    assert await FakeClock().sleep_until(100.0, wakeup) is True


async def test_past_deadline_returns_immediately() -> None:
    clock = FakeClock(10.0)
    assert await clock.sleep_until(5.0, asyncio.Event()) is False


async def test_wakeup_wins_when_both_fire_in_same_step() -> None:
    clock = FakeClock()
    wakeup = asyncio.Event()
    task = asyncio.create_task(clock.sleep_until(1.0, wakeup))
    await asyncio.sleep(0)

    wakeup.set()
    await clock.advance(1.0)
    assert await task is True
