"""The forecaster keeps the lcpf policy's bottom levels in step with its estimates."""

from __future__ import annotations

from taskflow.core.dag import Dag
from taskflow.core.events import EventBus, RunStarted, RunSucceeded
from taskflow.core.forecast.estimator import DurationEstimator
from taskflow.core.forecast.forecaster import Forecaster
from taskflow.core.policies import Lcpf
from taskflow.core.registry import PipelineSpec
from taskflow.storage.memory import InMemoryRunRepository
from tests.factories import define
from tests.fakes import FakeClock

# ta -> tb -> tc and ta -> td. Without history an estimate is timeout / 2.
TASKS = {
    "ta": define("ta", root=True, timeout=20),
    "tb": define("tb", ["ta"], timeout=20),
    "tc": define("tc", ["tb"], timeout=20),
    "td": define("td", ["ta"], timeout=4),
}
SPEC = PipelineSpec(
    root="ta",
    tasks=TASKS,
    dag=Dag.from_dependencies({t: d.depends_on for t, d in TASKS.items()}),
)


def make(lcpf: Lcpf, estimator: DurationEstimator | None = None) -> tuple[Forecaster, EventBus]:
    clock = FakeClock()
    forecaster = Forecaster(
        estimator=estimator or DurationEstimator(),
        repo=InMemoryRunRepository(),
        clock=clock,
        workers=2,
        priority=lcpf,
        get_pipeline_spec=lambda run_id: SPEC,
        on_bottom_levels=lcpf.update,
    )
    bus = EventBus()
    forecaster.subscribe(bus)
    return forecaster, bus


def levels(lcpf: Lcpf) -> dict[str, float | None]:
    return {t: lcpf.level(t) for t in TASKS}


def started(task_id: str) -> RunStarted:
    return RunStarted(run_id=1, pipeline_run_id=1, task_id=task_id, attempt=1, started_at=0.0)


async def test_levels_are_published_when_a_pipeline_run_is_first_seen():
    lcpf = Lcpf()
    _, bus = make(lcpf)

    await bus.publish(started("ta"))

    # c = 10, b = 10 + 10, d = 2, a = 10 + max(20, 2): all from timeout / 2.
    assert {t: lcpf.level(t) for t in ("ta", "tb", "tc", "td")} == {
        "ta": 30.0,
        "tb": 20.0,
        "tc": 10.0,
        "td": 2.0,
    }


async def test_levels_follow_the_history_after_each_success():
    lcpf = Lcpf()
    estimator = DurationEstimator()
    for _ in range(4):  # one short of MIN_HISTORY: d still falls back to timeout / 2
        estimator.add_duration("td", 50.0)
    _, bus = make(lcpf, estimator)
    await bus.publish(started("ta"))
    assert lcpf.level("td") == 2.0

    await bus.publish(
        RunSucceeded(
            run_id=2,
            pipeline_run_id=1,
            task_id="td",
            attempt=1,
            started_at=0.0,
            finished_at=50.0,
            duration=50.0,
        )
    )

    # d now has its own history (50). a, b, c share d's handler and have none, so they
    # borrow the handler pool (also 50): c = 50, b = 100, a = 50 + max(100, 50).
    assert {t: lcpf.level(t) for t in ("ta", "tb", "tc", "td")} == {
        "ta": 150.0,
        "tb": 100.0,
        "tc": 50.0,
        "td": 50.0,
    }


async def test_a_failing_callback_does_not_break_the_forecast():
    def broken(levels: object) -> None:
        raise RuntimeError("boom")

    forecaster = Forecaster(
        estimator=DurationEstimator(),
        repo=InMemoryRunRepository(),
        clock=FakeClock(),
        workers=2,
        priority=Lcpf(),
        get_pipeline_spec=lambda run_id: SPEC,
        on_bottom_levels=broken,
    )
    bus = EventBus()
    forecaster.subscribe(bus)

    await bus.publish(started("ta"))

    assert forecaster.get_forecast(1) is not None
