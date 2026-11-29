"""Response shapes and the wall-seconds -> ISO 8601 conversion at the API boundary.

The core and storage keep UTC Unix seconds; clients get ISO 8601 with an explicit
offset. Converting only here keeps one representation inside the service.
"""

from __future__ import annotations

from datetime import UTC, datetime
from typing import Any

from taskflow.core.coordinator import Coordinator
from taskflow.core.forecast.forecaster import Forecaster, PipelineForecast
from taskflow.models import PipelineRun, TaskDefinition, TaskRun


def to_iso(wall: float | None) -> str | None:
    """UTC Unix seconds -> ``"2027-01-15T08:00:00+00:00"``; ``None`` stays ``None``."""
    return None if wall is None else datetime.fromtimestamp(wall, UTC).isoformat()


def task_view(
    task: TaskDefinition, coordinator: Coordinator, forecaster: Forecaster
) -> dict[str, Any]:
    stats = forecaster_stats(forecaster, task.id)
    return {
        **task.model_dump(mode="json"),
        "next_tick_at": to_iso(coordinator.next_tick_at(task.id)),
        "duration_stats": stats,
    }


def forecaster_stats(forecaster: Forecaster, task_id: str) -> dict[str, Any] | None:
    """Duration statistics for a task from the DurationEstimator."""
    stats = forecaster._estimator.get_stats(task_id)
    if stats is None or not stats.window:
        return None
    n = len(stats.window)
    return {
        "sample_count": n,
        "median": round(stats.median(), 3),
        "p90": round(stats.quantile(0.9), 3),
        "ewma": round(stats.ewma, 3) if stats.ewma is not None else None,
        "confidence": forecaster._estimator.estimate(task_id).confidence,
    }


def task_run_view(run: TaskRun) -> dict[str, Any]:
    return {
        **run.model_dump(mode="json"),
        "scheduled_at": to_iso(run.scheduled_at),
        "started_at": to_iso(run.started_at),
        "finished_at": to_iso(run.finished_at),
    }


def pipeline_view(
    record: PipelineRun,
    runs: list[TaskRun],
    forecast: PipelineForecast | None = None,
) -> dict[str, Any]:
    return {
        **record.model_dump(mode="json"),
        "started_at": to_iso(record.started_at),
        "finished_at": to_iso(record.finished_at),
        "deadline_at": to_iso(record.deadline_at),
        "tasks": [_with_expected(task_run_view(run), forecast) for run in runs],
        "forecast": _forecast_view(forecast, record),
    }


def _forecast_view(forecast: PipelineForecast | None, record: PipelineRun) -> dict[str, Any] | None:
    if forecast is None:
        return None
    deadline = record.deadline_at
    late_by = max(0.0, forecast.finish_at - deadline) if deadline is not None else None
    return {
        "finish_at": to_iso(forecast.finish_at),
        "cpm_finish_at": to_iso(forecast.cpm_finish_at),
        "deadline": to_iso(deadline),
        "late_by_sec": late_by,
        "critical_path": forecast.critical_path,
        "bottleneck": forecast.bottleneck,
        "confidence": forecast.confidence,
        "preliminary": forecast.preliminary,
        "p50_at": to_iso(forecast.p50_at),
        "p90_at": to_iso(forecast.p90_at),
        "deadline_probability": forecast.deadline_probability,
        # Every unfinished task, including those whose run is not created yet
        # (waiting for parents): the run's "tasks" list does not have them.
        "tasks": {
            task_id: {
                "expected_start_at": to_iso(forecast.task_start_at.get(task_id)),
                "expected_finish_at": to_iso(at),
            }
            for task_id, at in sorted(forecast.task_finish_at.items(), key=lambda kv: kv[1])
        },
    }


def _with_expected(view: dict[str, Any], forecast: PipelineForecast | None) -> dict[str, Any]:
    """A task row plus its forecast finish; None once it is finished or with no forecast."""
    at = forecast.task_finish_at.get(view["task_id"]) if forecast is not None else None
    return {**view, "expected_finish_at": to_iso(at)}
