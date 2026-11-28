"""Coordinator ticks: roots fire on their schedule, task changes re-plan ticks."""

from __future__ import annotations

import logging
from datetime import UTC, datetime

import pytest

from taskflow.models import RunStatus as S
from tests.coordinator_env import make_env, settle
from tests.factories import define

EVERY_10S = {"kind": "interval", "value": "10"}


def iso(wall: float) -> str:
    return datetime.fromtimestamp(wall, UTC).isoformat()


async def test_interval_root_fires_on_schedule_and_stays_on_the_grid() -> None:
    env = make_env()
    async with env.scheduler_running():
        start = env.clock.wall()
        await env.coordinator.add_task(define("tick", schedule=EVERY_10S))
        assert env.coordinator.next_tick_at("tick") == start + 10

        await env.clock.advance(9.9)
        assert env.runner.started == []
        await env.clock.advance(0.1)
        assert env.runner.started_tasks() == ["tick"]
        assert env.coordinator.next_tick_at("tick") == start + 20

        env.runner.succeed("tick")
        await settle()
        await env.clock.advance(10)

    assert env.runner.started_tasks() == ["tick", "tick"]
    assert await env.pipeline_status(1) is S.SUCCESS


async def test_tick_during_an_active_run_is_skipped(caplog: pytest.LogCaptureFixture) -> None:
    env = make_env()
    async with env.scheduler_running():
        await env.coordinator.add_task(define("tick", schedule=EVERY_10S))
        await env.clock.advance(10)
        with caplog.at_level(logging.INFO):
            await env.clock.advance(10)  # the first run is still going

        assert env.runner.started_tasks() == ["tick"]
        assert "tick skipped" in caplog.text
        env.runner.succeed("tick")
        await settle()
        await env.clock.advance(10)

    assert env.runner.started_tasks() == ["tick", "tick"]


async def test_disable_enable_and_remove_replan_ticks() -> None:
    env = make_env()
    async with env.scheduler_running():
        await env.coordinator.add_task(define("tick", schedule=EVERY_10S, enabled=False))
        assert env.coordinator.next_tick_at("tick") is None
        await env.clock.advance(30)
        assert env.runner.started == []

        await env.coordinator.replace_task(define("tick", schedule=EVERY_10S))
        assert env.coordinator.next_tick_at("tick") == env.clock.wall() + 10

        await env.coordinator.remove_task("tick")
        assert env.coordinator.next_tick_at("tick") is None
        assert len(env.scheduler) == 0
        await env.clock.advance(30)

    assert env.runner.started == []


async def test_tick_of_a_task_disabled_after_booking_does_nothing() -> None:
    env = make_env()
    await env.coordinator.add_task(define("tick", schedule=EVERY_10S))
    # The definition changes between booking and firing without going through
    # replace_task (which would cancel the booked tick).
    env.registry.replace(define("tick", schedule=EVERY_10S, enabled=False))

    await env.coordinator.on_due("tick")

    assert env.runner.started == []


async def test_once_fires_once_and_past_once_never() -> None:
    env = make_env()
    async with env.scheduler_running():
        future = {"kind": "once", "value": iso(env.clock.wall() + 5)}
        past = {"kind": "once", "value": iso(env.clock.wall() - 5)}
        await env.coordinator.add_task(define("later", schedule=future))
        await env.coordinator.add_task(define("earlier", schedule=past))
        assert env.coordinator.next_tick_at("earlier") is None

        await env.clock.advance(5)
        assert env.runner.started_tasks() == ["later"]
        assert env.coordinator.next_tick_at("later") is None
        env.runner.succeed("later")
        await settle()
        await env.clock.advance(100)

    assert env.runner.started_tasks() == ["later"]


async def test_cron_root_fires_at_its_next_match() -> None:
    env = make_env()
    start = env.clock.wall()  # 2027-01-15T08:00:00Z, a Friday
    assert iso(start) == "2027-01-15T08:00:00+00:00"
    async with env.scheduler_running():
        await env.coordinator.add_task(
            define("daily", schedule={"kind": "cron", "value": "30 8 * * *"})
        )
        assert env.coordinator.next_tick_at("daily") == start + 30 * 60

        await env.clock.advance(30 * 60 - 1)
        assert env.runner.started == []
        await env.clock.advance(1)

        assert env.runner.started_tasks() == ["daily"]
        assert env.coordinator.next_tick_at("daily") == start + 30 * 60 + 86400


async def test_run_gets_the_deadline_of_its_root() -> None:
    env = make_env(
        define("with_sla", root=True, deadline="23:59"),
        define("without", root=True),
    )

    with_sla = await env.coordinator.start_pipeline("with_sla")
    without = await env.coordinator.start_pipeline("without")

    assert with_sla.deadline_at is not None
    assert 0 < with_sla.deadline_at - with_sla.started_at <= 24 * 3600
    assert without.deadline_at is None
