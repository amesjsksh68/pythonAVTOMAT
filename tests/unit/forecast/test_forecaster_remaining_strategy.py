"""The remaining time of a running task follows the forecast strategy.

Before, the conditional estimate always took the plain median of the whole window,
so after a regime change an ``ewma`` forecast kept running tasks on the old regime
until the window turned over (benchmarks/forecast_scenarios.py, scenario 3).
"""

from __future__ import annotations

from typing import Literal

import pytest

from taskflow.core.dag import Dag
from taskflow.core.events import EventBus, RunStarted
from taskflow.core.forecast.estimator import DurationEstimator
from taskflow.core.forecast.forecaster import Forecaster
from taskflow.core.policies import fifo
from taskflow.core.registry import PipelineSpec
from taskflow.storage.memory import InMemoryRunRepository
from tests.factories import define
from tests.fakes import FakeClock

TASKS = {"solo": define("solo", root=True, timeout=7200)}
SPEC = PipelineSpec(root="solo", tasks=TASKS, dag=Dag.from_dependencies({"solo": []}))
# 45 runs of the old regime (100 s), then the task became 3x slower (300 s).
HISTORY = [100.0] * 45 + [300.0] * 5


async def remaining_after(strategy: Literal["median", "ewma", "p90"], elapsed: float) -> float:
    clock = FakeClock()
    estimator = DurationEstimator(default_strategy=strategy)
    for d in HISTORY:
        estimator.add_duration("solo", d)
    forecaster = Forecaster(
        estimator=estimator,
        repo=InMemoryRunRepository(),
        clock=clock,
        workers=1,
        priority=fifo,
        get_pipeline_spec=lambda run_id: SPEC,
    )
    bus = EventBus()
    forecaster.subscribe(bus)
    await bus.publish(
        RunStarted(run_id=1, pipeline_run_id=1, task_id="solo", attempt=1, started_at=0.0)
    )

    await clock.advance(elapsed)
    await forecaster.recheck()

    forecast = forecaster.get_forecast(1)
    assert forecast is not None
    return forecast.finish_at - clock.wall()


@pytest.mark.parametrize(
    ("strategy", "expected"),
    [
        # 50 s in, every run survives: 45 tails of 50 s and 5 of 250 s.
        ("median", 50.0),  # the old regime still holds the majority
        ("ewma", 250.0),  # the five recent runs carry ~83 % of the weight
        ("p90", 70.0),  # Type 7 quantile between the 45th tail (50) and the 46th (250)
    ],
)
async def test_running_task_remaining_follows_the_strategy(
    strategy: Literal["median", "ewma", "p90"], expected: float
) -> None:
    assert await remaining_after(strategy, 50.0) == pytest.approx(expected)
