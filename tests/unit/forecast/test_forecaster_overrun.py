"""A task that hangs far past its history moves the forecast later, and the periodic
re-check turns that into an SLA alert before the deadline, not after the task ends.

Scenario: ``fetch -> load``. ``load`` ran ten times for about a minute; now it hangs.
The deadline is 30 minutes after the start. Time is a FakeClock, so the "hour" is free.
"""

from __future__ import annotations

from taskflow.core.dag import Dag
from taskflow.core.events import (
    EventBus,
    PipelineFinished,
    RunStarted,
    RunSucceeded,
    SlaAtRisk,
)
from taskflow.core.forecast.estimator import DurationEstimator
from taskflow.core.forecast.forecaster import Forecaster
from taskflow.core.policies import fifo
from taskflow.core.registry import PipelineSpec
from taskflow.models import RunStatus
from taskflow.storage.memory import InMemoryRunRepository
from tests.factories import define
from tests.fakes import FakeClock

RUN = 1
FETCH_SEC = 5.0
LOAD_HISTORY = [55.0, 57.0, 58.0, 59.0, 60.0, 60.0, 61.0, 62.0, 63.0, 65.0]
DEADLINE_AFTER = 1800.0  # 30 min after the start


def spec(load_timeout: float) -> PipelineSpec:
    tasks = {
        "fetch": define("fetch", root=True),
        "load": define("load", ["fetch"], timeout=load_timeout),
    }
    return PipelineSpec(
        root="fetch",
        tasks=tasks,
        dag=Dag.from_dependencies({t: d.depends_on for t, d in tasks.items()}),
    )


class Env:
    """A forecaster with history, a deadline and a bus that collects SLA alerts."""

    def __init__(self, *, load_timeout: float = 7200.0, recheck: float | None = None) -> None:
        self.clock = FakeClock()
        self.start_wall = self.clock.wall()
        estimator = DurationEstimator()
        for d in LOAD_HISTORY:
            estimator.add_duration("load", d)
            estimator.add_duration("fetch", FETCH_SEC)
        pipeline = spec(load_timeout)
        self.forecaster = Forecaster(
            estimator=estimator,
            repo=InMemoryRunRepository(),
            clock=self.clock,
            workers=2,
            priority=fifo,
            get_pipeline_spec=lambda run_id: pipeline,
            get_pipeline_deadline=lambda run_id: self.start_wall + DEADLINE_AFTER,
            recheck_interval_sec=recheck,
        )
        self.bus = EventBus()
        self.forecaster.subscribe(self.bus)
        self.alerts: list[tuple[float, SlaAtRisk]] = []
        self.bus.subscribe(SlaAtRisk, lambda e: self.alerts.append((self.clock.now(), e)))

    async def start_load(self) -> None:
        """fetch runs its usual 5 s and succeeds; load starts at t = 5 s and never ends."""
        await self.bus.publish(started("fetch", self.clock.wall()))
        await self.clock.advance(FETCH_SEC)
        await self.bus.publish(
            RunSucceeded(
                run_id=1,
                pipeline_run_id=RUN,
                task_id="fetch",
                attempt=1,
                started_at=self.start_wall,
                finished_at=self.clock.wall(),
                duration=FETCH_SEC,
            )
        )
        await self.bus.publish(started("load", self.clock.wall()))

    def finish_at(self) -> float:
        forecast = self.forecaster.get_forecast(RUN)
        assert forecast is not None
        return forecast.finish_at


def started(task_id: str, at: float) -> RunStarted:
    return RunStarted(run_id=2, pipeline_run_id=RUN, task_id=task_id, attempt=1, started_at=at)


async def test_hanging_task_raises_the_sla_alert_before_the_deadline() -> None:
    env = Env()
    await env.start_load()
    assert env.alerts == []  # a normal minute fits easily

    for _ in range(60):  # re-check every minute for an hour
        await env.clock.advance(60.0)
        await env.forecaster.recheck()

    # Past its history load is forecast to need as long again as it has run:
    # finish = now + (now - 5). That crosses the deadline once 2t - 5 > 1800, i.e. at
    # t > 902.5 s. The checks run every minute from t = 5 (65, 125, ...), so the first
    # one past that is t = 905 s, almost 15 min before the deadline.
    first_at, first = env.alerts[0]
    assert first_at == 905.0
    assert first_at < DEADLINE_AFTER
    assert first.bottleneck == "load"
    assert not first.preliminary  # ten runs of history: a real alert, not a cold start


async def test_without_the_recheck_a_hanging_task_stays_silent() -> None:
    # The gap this change closes: events alone never re-check the SLA while load runs.
    env = Env()
    await env.start_load()

    await env.clock.advance(3600.0)

    assert env.alerts == []


async def test_a_slightly_late_task_keeps_the_mild_estimate() -> None:
    # 62 s is past the median (60) but inside the history (max 65): an ordinary late
    # run, not a hang. Too few longer runs for the conditional estimate (63, 65), so the
    # heuristic floor applies: max(60 - 62, 0.25 * 60) = 15 s.
    env = Env()
    await env.start_load()

    await env.clock.advance(62.0)
    await env.forecaster.recheck()

    assert env.finish_at() == env.clock.wall() + 15.0


async def test_the_forecast_never_goes_past_the_timeout() -> None:
    # load is cancelled at 600 s, so 400 s in at most 200 s are left, not 400.
    env = Env(load_timeout=600.0)
    await env.start_load()

    await env.clock.advance(400.0)
    await env.forecaster.recheck()

    assert env.finish_at() == env.start_wall + FETCH_SEC + 600.0


async def test_a_finished_run_is_not_rechecked() -> None:
    env = Env()
    await env.start_load()
    await env.bus.publish(
        PipelineFinished(
            pipeline_run_id=RUN,
            root_task="fetch",
            status=RunStatus.CANCELLED,
            finished_at=env.clock.wall(),
        )
    )

    await env.clock.advance(3600.0)
    await env.forecaster.recheck()

    assert env.alerts == []


async def test_the_loop_rechecks_on_its_own_once_started() -> None:
    env = Env(recheck=60.0)
    await env.forecaster.start()
    await env.clock.advance(0)  # the loop reaches its first sleep at t = 0
    try:
        await env.start_load()
        await env.clock.advance(1000.0)
    finally:
        await env.forecaster.stop()

    # The loop's ticks fall on whole minutes (60, 120, ...): the first past 902.5 s is
    # 960 s. Not 905 as with checks counted from t = 5: the loop keeps its own schedule.
    assert [at for at, _ in env.alerts] == [960.0]


async def test_stop_ends_the_loop_and_both_calls_are_idempotent() -> None:
    env = Env(recheck=60.0)
    await env.forecaster.start()
    await env.forecaster.start()
    await env.clock.advance(0)  # let the loop task reach its first sleep
    assert env.clock.sleepers == 1  # one loop, not two

    await env.forecaster.stop()
    await env.forecaster.stop()
    assert env.clock.sleepers == 0


async def test_without_an_interval_start_launches_nothing() -> None:
    env = Env(recheck=None)
    await env.forecaster.start()
    await env.clock.advance(0)
    assert env.clock.sleepers == 0
    await env.forecaster.stop()
