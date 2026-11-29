"""Per-task forecast: every unfinished task gets its finish (and, if not started, its
start) from the same simulation that gives the pipeline's ``finish_at``."""

from __future__ import annotations

import pytest

from taskflow.core.dag import Dag
from taskflow.core.events import EventBus, RunStarted, RunSucceeded
from taskflow.core.forecast.estimator import DurationEstimator
from taskflow.core.forecast.forecaster import Forecaster, PipelineForecast
from taskflow.core.policies import fifo
from taskflow.core.registry import PipelineSpec
from taskflow.storage.memory import InMemoryRunRepository
from tests.factories import define
from tests.fakes import FakeClock

# ta -> {tb, tc}, one worker: tb and tc cannot overlap.
TASKS = {"ta": define("ta", root=True), "tb": define("tb"), "tc": define("tc")}
SPEC = PipelineSpec(
    root="ta",
    tasks=TASKS,
    dag=Dag.from_dependencies({"ta": [], "tb": ["ta"], "tc": ["ta"]}),
)
DURATIONS = {"ta": 10.0, "tb": 20.0, "tc": 30.0}


async def started_pipeline() -> tuple[Forecaster, EventBus, FakeClock]:
    clock = FakeClock()
    estimator = DurationEstimator()
    for task_id, d in DURATIONS.items():
        for _ in range(5):
            estimator.add_duration(task_id, d)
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
        RunStarted(run_id=1, pipeline_run_id=1, task_id="ta", attempt=1, started_at=clock.wall())
    )
    return forecaster, bus, clock


def get(forecaster: Forecaster) -> PipelineForecast:
    forecast = forecaster.get_forecast(1)
    assert forecast is not None
    return forecast


async def test_every_unfinished_task_has_a_finish_and_waiting_ones_a_start() -> None:
    forecaster, _, clock = await started_pipeline()
    forecast = get(forecaster)
    now = clock.wall()

    assert set(forecast.task_finish_at) == {"ta", "tb", "tc"}
    assert forecast.task_finish_at["ta"] == pytest.approx(now + 10)
    assert set(forecast.task_start_at) == {"tb", "tc"}  # ta is running: its start is a fact
    for t in ("tb", "tc"):
        assert forecast.task_finish_at[t] - forecast.task_start_at[t] == pytest.approx(DURATIONS[t])
    # One worker: tb and tc run one after the other, right after ta.
    first, second = sorted(("tb", "tc"), key=forecast.task_start_at.__getitem__)
    assert forecast.task_start_at[first] == pytest.approx(now + 10)
    assert forecast.task_start_at[second] == pytest.approx(forecast.task_finish_at[first])
    assert max(forecast.task_finish_at.values()) == pytest.approx(forecast.finish_at)


async def test_a_finished_task_leaves_the_per_task_forecast() -> None:
    forecaster, bus, clock = await started_pipeline()
    start = clock.wall()
    await clock.advance(10)
    await bus.publish(
        RunSucceeded(
            run_id=1,
            pipeline_run_id=1,
            task_id="ta",
            attempt=1,
            started_at=start,
            finished_at=clock.wall(),
            duration=10.0,
        )
    )

    forecast = get(forecaster)
    assert set(forecast.task_finish_at) == {"tb", "tc"}
    assert "ta" not in forecast.task_start_at
