"""Response shapes and the wall-seconds -> ISO 8601 conversion at the API boundary.

The core and storage keep UTC Unix seconds; clients get ISO 8601 with an explicit
offset. Converting only here keeps one representation inside the service.
"""

from __future__ import annotations

from datetime import UTC, datetime
from typing import Any

from taskflow.core.coordinator import Coordinator
from taskflow.models import PipelineRun, TaskDefinition, TaskRun


def to_iso(wall: float | None) -> str | None:
    """UTC Unix seconds -> ``"2027-01-15T08:00:00+00:00"``; ``None`` stays ``None``."""
    return None if wall is None else datetime.fromtimestamp(wall, UTC).isoformat()


def task_view(task: TaskDefinition, coordinator: Coordinator) -> dict[str, Any]:
    return {
        **task.model_dump(mode="json"),
        "next_tick_at": to_iso(coordinator.next_tick_at(task.id)),
    }


def task_run_view(run: TaskRun) -> dict[str, Any]:
    return {
        **run.model_dump(mode="json"),
        "scheduled_at": to_iso(run.scheduled_at),
        "started_at": to_iso(run.started_at),
        "finished_at": to_iso(run.finished_at),
    }


def pipeline_view(record: PipelineRun, runs: list[TaskRun]) -> dict[str, Any]:
    return {
        **record.model_dump(mode="json"),
        "started_at": to_iso(record.started_at),
        "finished_at": to_iso(record.finished_at),
        "deadline_at": to_iso(record.deadline_at),
        "tasks": [task_run_view(run) for run in runs],
    }
