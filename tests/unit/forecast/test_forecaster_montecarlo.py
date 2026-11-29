"""Forecaster + MonteCarloEngine: a running task's spread reaches the forecast.

``load`` is the last task and it is running, so the Monte Carlo interval comes from
sampling its remaining time alone. Before running tasks were sampled, p50 == p90.
"""

from __future__ import annotations

import random

from taskflow.core.dag import Dag
from taskflow.core.events import EventBus, RunStarted
from taskflow.core.forecast.estimator import DurationEstimator
from taskflow.core.forecast.forecaster import Forecaster
from taskflow.core.forecast.montecarlo import MonteCarloEngine
from taskflow.core.policies import fifo
from taskflow.core.registry import PipelineSpec
from taskflow.storage.memory import InMemoryRunRepository
from tests.factories import define
from tests.fakes import FakeClock

LOAD_HISTORY = [float(d) for d in range(40, 81, 2)]  # 40..80 s, median 60


def make(history: list[float]) -> tuple[Forecaster, EventBus, FakeClock]:
    clock = FakeClock()
    estimator = DurationEstimator()
    for d in history:
        estimator.add_duration("load", d)
    tasks = {"load": define("load", root=True)}
    spec = PipelineSpec(
        root="load",
        tasks=tasks,
        dag=Dag.from_dependencies({t: d.depends_on for t, d in tasks.items()}),
    )
    forecaster = Forecaster(
        estimator=estimator,
        repo=InMemoryRunRepository(),
        clock=clock,
        workers=1,
        priority=fifo,
        get_pipeline_spec=lambda run_id: spec,
        mc_engine=MonteCarloEngine(rng=random.Random(1), n_trials=500),
    )
    bus = EventBus()
    forecaster.subscribe(bus)
    return forecaster, bus, clock


async def start_load_and_wait(bus: EventBus, clock: FakeClock, seconds: float) -> float:
    start = clock.wall()
    await bus.publish(
        RunStarted(run_id=1, pipeline_run_id=1, task_id="load", attempt=1, started_at=start)
    )
    await clock.advance(seconds)
    return start


async def test_a_running_tasks_spread_reaches_p50_and_p90() -> None:
    forecaster, bus, clock = make(LOAD_HISTORY)
    start = await start_load_and_wait(bus, clock, 50.0)
    await forecaster.recheck()

    forecast = forecaster.get_forecast(1)
    assert forecast is not None
    assert forecast.p50_at is not None
    assert forecast.p90_at is not None
    # Ran 50 s, history 40..80: it ends 2..30 s from now, and the interval shows it.
    now = start + 50.0
    assert now + 2.0 <= forecast.p50_at < forecast.p90_at <= now + 30.0


async def test_no_monte_carlo_until_every_unfinished_task_has_history() -> None:
    # Four runs (below MIN_HISTORY): a probability built on them would be a guess.
    forecaster, bus, clock = make(LOAD_HISTORY[:4])
    await start_load_and_wait(bus, clock, 10.0)
    await forecaster.recheck()

    forecast = forecaster.get_forecast(1)
    assert forecast is not None
    assert forecast.p50_at is None
    assert forecast.p90_at is None
    assert forecast.deadline_probability is None
