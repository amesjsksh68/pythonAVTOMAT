"""Forecast accuracy benchmark: MAE / RMSE table (PLAN.md 5.9.7).

Runs a synthetic pipeline many times with the ``sleep`` handler (jitter + outliers),
recording forecast snapshots at the 25 / 50 / 75 % milestones and actual finish times.
Then prints a table of MAE and RMSE for each (method x strategy) combination.

Usage::

    uv run python -m benchmarks.forecast_accuracy
    uv run python -m benchmarks.forecast_accuracy --runs 200 --workers 3
"""

from __future__ import annotations

import argparse
import asyncio
import contextlib
import math
import random
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

# Allow ``python -m benchmarks.forecast_accuracy`` from the repo root.
sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from taskflow.core.clock import RealClock
from taskflow.core.coordinator import Coordinator
from taskflow.core.events import EventBus
from taskflow.core.executor import Executor
from taskflow.core.forecast.estimator import DurationEstimator
from taskflow.core.forecast.forecaster import Forecaster
from taskflow.core.policies import fifo
from taskflow.core.registry import TaskRegistry
from taskflow.core.scheduler import Scheduler
from taskflow.handlers import builtin  # noqa: F401
from taskflow.handlers.registry import HANDLERS, validation_context
from taskflow.models import PipelineRun, RunStatus, TaskDefinition
from taskflow.storage.sqlite import SqliteStorage

# ---------------------------------------------------------------------------
# Benchmark pipeline: A -> B -> C -> D (linear, 4 tasks)
# Each task sleeps ~seconds with 20 % jitter and 5 % chance of a 5x outlier.
# ---------------------------------------------------------------------------
PIPELINE: list[tuple[str, list[str], float]] = [
    ("ta", [], 2.0),
    ("tb", ["ta"], 3.0),
    ("tc", ["tb"], 1.5),
    ("td", ["tc"], 2.5),
]


@dataclass
class _Snapshot:
    pipeline_run_id: int
    taken_at: float
    progress: float
    method: str
    strategy: str
    predicted_finish_at: float


class _TrackingRepo:
    """Thin proxy for SqliteStorage that also records forecast snapshots in memory."""

    def __init__(self, inner: SqliteStorage) -> None:
        self._inner = inner
        self.snapshots: list[_Snapshot] = []
        self.actual_finish: dict[int, float] = {}

    def __getattr__(self, name: str) -> Any:
        return getattr(self._inner, name)

    async def save_forecast_snapshot(
        self,
        *,
        pipeline_run_id: int,
        taken_at: float,
        progress: float,
        method: str,
        strategy: str,
        predicted_finish_at: float,
    ) -> None:
        self.snapshots.append(
            _Snapshot(pipeline_run_id, taken_at, progress, method, strategy, predicted_finish_at)
        )

    # Delegate task_duration_history to inner storage.
    async def task_duration_history(self, limit: int = 50) -> dict[str, list[float]]:
        return await self._inner.task_duration_history(limit)


async def _run_once(repo: _TrackingRepo, run_index: int, max_concurrent: int) -> None:
    """Run the pipeline once and record the actual finish time."""
    clock = RealClock()
    bus = EventBus()
    rng = random.Random(run_index)

    coordinator: Coordinator

    async def on_due(key: str) -> None:
        await coordinator.on_due(key)

    scheduler = Scheduler(clock, on_due)
    registry = TaskRegistry()
    coordinator = Coordinator(
        registry=registry,
        repo=repo,
        tasks=repo,
        runner=Executor(HANDLERS, bus, clock),
        timer=scheduler,
        bus=bus,
        clock=clock,
        rng=rng,
        max_concurrent=max_concurrent,
        max_active_runs=1000,
    )

    estimator = DurationEstimator(default_strategy="median", alpha=0.3)

    def _get_spec(run_id: int) -> object:
        state = coordinator.active_pipeline(run_id)
        return state.spec if state is not None else None

    forecaster = Forecaster(
        estimator=estimator,
        repo=repo,
        clock=clock,
        workers=max_concurrent,
        priority=fifo,
        get_pipeline_spec=_get_spec,  # type: ignore[arg-type]
    )
    forecaster.subscribe(bus)
    await forecaster.warm_up()

    ctx = validation_context(HANDLERS)
    for task_id, deps, seconds in PIPELINE:
        task = TaskDefinition.model_validate(
            {
                "id": task_id,
                "handler": "sleep",
                "params": {
                    "seconds": seconds,
                    "jitter": 0.2,
                    "outlier_p": 0.05,
                    "outlier_factor": 5.0,
                },
                "depends_on": deps,
                **({"schedule": {"kind": "interval", "value": "86400"}} if not deps else {}),
            },
            context=ctx,
        )
        await coordinator.add_task(task)

    record: PipelineRun = await coordinator.start_pipeline("ta")
    run_id = record.id

    loop_task = asyncio.create_task(scheduler.run(), name="scheduler")
    deadline = time.monotonic() + 120
    while True:
        pr = await repo._inner.get_pipeline_run(run_id)
        if pr and pr.status in (RunStatus.SUCCESS, RunStatus.FAILED, RunStatus.CANCELLED):
            break
        if time.monotonic() > deadline:
            raise TimeoutError(f"run {run_id} did not finish in 120 s")
        await asyncio.sleep(0.05)

    loop_task.cancel()
    with contextlib.suppress(asyncio.CancelledError):
        await loop_task
    await coordinator.aclose()

    if pr and pr.finished_at:
        repo.actual_finish[run_id] = pr.finished_at


def _mae(errors: list[float]) -> float:
    return sum(abs(e) for e in errors) / len(errors) if errors else float("nan")


def _rmse(errors: list[float]) -> float:
    return math.sqrt(sum(e**2 for e in errors) / len(errors)) if errors else float("nan")


def print_table(snapshots: list[_Snapshot], actual: dict[int, float]) -> None:
    methods = sorted({s.method for s in snapshots})
    strategies = sorted({s.strategy for s in snapshots})
    milestones = sorted({s.progress for s in snapshots})

    print()
    print("Forecast accuracy — MAE / RMSE (seconds)")
    print("=" * 70)

    header = (
        f"{'Milestone':>10}  {'Method':>12}  {'Strategy':>10}  {'MAE':>8}  {'RMSE':>8}  {'N':>5}"
    )
    print(header)
    print("-" * 70)

    for milestone in milestones:
        for method in methods:
            for strategy in strategies:
                errors = [
                    s.predicted_finish_at - actual[s.pipeline_run_id]
                    for s in snapshots
                    if s.progress == milestone
                    and s.method == method
                    and s.strategy == strategy
                    and s.pipeline_run_id in actual
                ]
                n = len(errors)
                mae = _mae(errors)
                rmse = _rmse(errors)
                print(
                    f"{milestone:>10.0%}  {method:>12}  {strategy:>10}  "
                    f"{mae:>8.2f}  {rmse:>8.2f}  {n:>5}"
                )
        print()


async def main(n_runs: int, workers: int) -> None:
    ctx = validation_context(HANDLERS)
    inner = SqliteStorage(":memory:", validation_context=ctx)
    repo = _TrackingRepo(inner)
    await inner.start()

    print(f"Running {n_runs} pipeline(s) sequentially (workers={workers})…")
    for i in range(n_runs):
        await _run_once(repo, i, workers)
        if (i + 1) % 10 == 0 or i + 1 == n_runs:
            print(f"  {i + 1}/{n_runs}", end="\r", flush=True)

    await inner.stop()
    print()
    print_table(repo.snapshots, repo.actual_finish)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Forecast accuracy benchmark")
    parser.add_argument("--runs", type=int, default=50, help="pipeline runs (default 50)")
    parser.add_argument("--workers", type=int, default=2, help="worker slots (default 2)")
    args = parser.parse_args()
    asyncio.run(main(args.runs, args.workers))
