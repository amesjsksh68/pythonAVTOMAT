"""A task that hangs far past its history moves the forecast later, and the periodic
re-check turns that into an SLA alert before the deadline, not after the task ends.
The re-check also reports the hang itself (``TaskOverrun``), deadline or not.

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
    TaskOverrun,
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

    def __init__(
        self,
        *,
        load_timeout: float = 7200.0,
        recheck: float | None = None,
        load_history: list[float] = LOAD_HISTORY,
        deadline_after: float | None = DEADLINE_AFTER,
    ) -> None:
        self.clock = FakeClock()
        self.start_wall = self.clock.wall()
        estimator = DurationEstimator()
        for _ in range(10):
            estimator.add_duration("fetch", FETCH_SEC)
        for d in load_history:
            estimator.add_duration("load", d)
        deadline = None if deadline_after is None else self.start_wall + deadline_after
        pipeline = spec(load_timeout)
        self.forecaster = Forecaster(
            estimator=estimator,
            repo=InMemoryRunRepository(),
            clock=self.clock,
            workers=2,
            priority=fifo,
            get_pipeline_spec=lambda run_id: pipeline,
            get_pipeline_deadline=lambda run_id: deadline,
            recheck_interval_sec=recheck,
        )
        self.bus = EventBus()
        self.forecaster.subscribe(self.bus)
        self.alerts: list[tuple[float, SlaAtRisk]] = []
        self.bus.subscribe(SlaAtRisk, lambda e: self.alerts.append((self.clock.now(), e)))
        self.overruns: list[tuple[float, TaskOverrun]] = []
        self.bus.subscribe(TaskOverrun, lambda e: self.overruns.append((self.clock.now(), e)))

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

    async def recheck_every_minute(self, minutes: int) -> None:
        for _ in range(minutes):
            await self.clock.advance(60.0)
            await self.forecaster.recheck()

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


# ---------------------------------------------------------------------------
# TaskOverrun: the hang itself, then reminders as the threshold doubles
# ---------------------------------------------------------------------------


async def test_overrun_is_reported_at_three_medians() -> None:
    # load: median 60 s, longest 65 s. Past 65 s is not enough (120 s at t = 125 is
    # silent); 3 x 60 = 180 s is, reached at the check at t = 185.
    env = Env()
    await env.start_load()

    await env.recheck_every_minute(4)

    assert [at for at, _ in env.overruns] == [185.0]
    overrun = env.overruns[0][1]
    assert (overrun.task_id, overrun.root_task, overrun.pipeline_run_id) == ("load", "fetch", RUN)
    assert overrun.elapsed == 180.0
    assert overrun.typical == 60.0
    assert not overrun.reminder


async def test_reminders_come_each_time_the_threshold_doubles() -> None:
    # 180 s, then 360, 720, 1440, 2880 s (6, 12, 24, 48 medians): an hour, five messages.
    env = Env()
    await env.start_load()

    await env.recheck_every_minute(60)

    assert [e.elapsed for _, e in env.overruns] == [180.0, 360.0, 720.0, 1440.0, 2880.0]
    assert [e.reminder for _, e in env.overruns] == [False, True, True, True, True]


async def test_a_late_recheck_does_not_shift_the_reminders() -> None:
    # Checks at 200 s and 400 s: the reminder is due at 360 s (twice the 180 s
    # threshold), not at 400 s (twice the elapsed time of the first alert).
    env = Env()
    await env.start_load()

    for elapsed in (200.0, 400.0, 700.0, 730.0):
        await env.clock.advance(elapsed - (env.clock.now() - FETCH_SEC))
        await env.forecaster.recheck()

    assert [e.elapsed for _, e in env.overruns] == [200.0, 400.0, 730.0]


async def test_a_long_pause_gives_one_reminder_not_a_burst() -> None:
    env = Env()
    await env.start_load()
    await env.recheck_every_minute(3)  # first alert at 180 s

    await env.clock.advance(2000.0)  # 2180 s: past 360, 720 and 1440 at once
    await env.forecaster.recheck()
    await env.recheck_every_minute(11)  # up to 2840 s: the next one is due at 2880

    assert [e.elapsed for _, e in env.overruns] == [180.0, 2180.0]


async def test_overrun_does_not_need_a_deadline() -> None:
    env = Env(deadline_after=None)
    await env.start_load()

    await env.recheck_every_minute(4)

    assert [at for at, _ in env.overruns] == [185.0]
    assert env.alerts == []  # no deadline, so no SLA alert


async def test_a_new_attempt_can_be_reported_again() -> None:
    env = Env()
    await env.start_load()
    await env.recheck_every_minute(3)
    assert len(env.overruns) == 1

    await env.bus.publish(started("load", env.clock.wall()))  # e.g. a retry after timeout
    await env.recheck_every_minute(3)

    assert [at for at, _ in env.overruns] == [185.0, 365.0]


async def test_no_overrun_without_history_of_its_own() -> None:
    # Four runs (below MIN_HISTORY): "usual" would be a guess, the alert noise.
    env = Env(load_history=LOAD_HISTORY[:4])
    await env.start_load()

    await env.recheck_every_minute(60)

    assert env.overruns == []


async def test_a_heavy_tail_inside_the_history_is_not_an_overrun() -> None:
    # Median 60 s, but load once took 600 s: 300 s (5 medians) is slow, not unheard of.
    env = Env(load_history=[*LOAD_HISTORY, 600.0])
    await env.start_load()

    await env.recheck_every_minute(5)
    assert env.overruns == []

    await env.recheck_every_minute(6)  # now 660 s: past the longest run as well
    assert [at for at, _ in env.overruns] == [665.0]
