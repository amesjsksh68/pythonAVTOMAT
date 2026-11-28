"""In-memory repositories: for core tests and for running without a database.

Same interface and semantics as ``SqliteStorage``, so the core cannot tell them apart
(the contract tests run against both). Nothing survives a restart.
"""

from __future__ import annotations

import itertools

from taskflow.core.ports import StoredTask
from taskflow.models import PipelineRun, RunStatus, TaskDefinition, TaskRun


class InMemoryTaskRepository:
    """Definitions keyed by id."""

    def __init__(self) -> None:
        self._tasks: dict[str, StoredTask] = {}

    async def list_tasks(self) -> list[StoredTask]:
        return [self._tasks[task_id] for task_id in sorted(self._tasks)]

    async def save_task(self, task: TaskDefinition, *, created_at: float) -> None:
        existing = self._tasks.get(task.id)
        if existing is not None:
            created_at = existing.created_at
        self._tasks[task.id] = StoredTask(task, created_at)

    async def delete_task(self, task_id: str) -> None:
        self._tasks.pop(task_id, None)


class InMemoryRunRepository:
    """Dicts keyed by id. Records are frozen, so storing references is safe."""

    def __init__(self) -> None:
        self._pipelines: dict[int, PipelineRun] = {}
        # dict keeps insertion order, and ids grow, so iteration order = creation order.
        self._task_runs: dict[int, TaskRun] = {}
        self._pipeline_ids = itertools.count(1)
        self._task_run_ids = itertools.count(1)

    async def create_pipeline_run(
        self, *, root_task: str, started_at: float, deadline_at: float | None
    ) -> tuple[PipelineRun, TaskRun]:
        pipeline = PipelineRun(
            id=next(self._pipeline_ids),
            root_task=root_task,
            status=RunStatus.RUNNING,
            started_at=started_at,
            deadline_at=deadline_at,
        )
        # Both records are built before either is stored: nothing to roll back.
        root = self._new_task_run(pipeline.id, root_task, RunStatus.PENDING, started_at)
        self._pipelines[pipeline.id] = pipeline
        self._task_runs[root.id] = root
        return pipeline, root

    async def create_task_run(
        self, *, pipeline_run_id: int, task_id: str, status: RunStatus, scheduled_at: float
    ) -> TaskRun:
        if pipeline_run_id not in self._pipelines:
            raise KeyError(f"pipeline run {pipeline_run_id} does not exist")
        run = self._new_task_run(pipeline_run_id, task_id, status, scheduled_at)
        self._task_runs[run.id] = run
        return run

    async def save_task_run(self, run: TaskRun) -> None:
        if run.id not in self._task_runs:
            raise KeyError(f"task run {run.id} does not exist")
        self._task_runs[run.id] = run

    async def save_pipeline_run(self, run: PipelineRun) -> None:
        if run.id not in self._pipelines:
            raise KeyError(f"pipeline run {run.id} does not exist")
        self._pipelines[run.id] = run

    async def get_pipeline_run(self, pipeline_run_id: int) -> PipelineRun | None:
        return self._pipelines.get(pipeline_run_id)

    async def unfinished_pipeline_runs(self) -> list[PipelineRun]:
        return [p for p in self._pipelines.values() if p.status is RunStatus.RUNNING]

    async def last_pipeline_started_at(self, root_task: str) -> float | None:
        starts = [p.started_at for p in self._pipelines.values() if p.root_task == root_task]
        return max(starts, default=None)

    async def pipeline_task_runs(self, pipeline_run_id: int) -> list[TaskRun]:
        return [r for r in self._task_runs.values() if r.pipeline_run_id == pipeline_run_id]

    async def list_task_runs(
        self, *, task_id: str | None = None, status: RunStatus | None = None, limit: int = 50
    ) -> list[TaskRun]:
        found: list[TaskRun] = []
        for run in reversed(self._task_runs.values()):
            if (task_id is None or run.task_id == task_id) and (
                status is None or run.status is status
            ):
                found.append(run)
                if len(found) == limit:
                    break
        return found

    async def task_duration_history(self, limit: int = 50) -> dict[str, list[float]]:
        buckets: dict[str, list[float]] = {}
        for run in self._task_runs.values():
            if run.status is RunStatus.SUCCESS and run.duration_sec is not None:
                buckets.setdefault(run.task_id, []).append(run.duration_sec)
        return {tid: durations[-limit:] for tid, durations in buckets.items()}

    async def run_duration_history(self, limit: int = 50) -> list[dict[str, float]]:
        # In-memory: no persistent run history for MC bootstrap warm-up.
        return []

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
        # In-memory: snapshots are not stored (used only for accuracy measurement via SQLite).
        pass

    def _new_task_run(
        self, pipeline_run_id: int, task_id: str, status: RunStatus, scheduled_at: float
    ) -> TaskRun:
        return TaskRun(
            id=next(self._task_run_ids),
            pipeline_run_id=pipeline_run_id,
            task_id=task_id,
            status=status,
            scheduled_at=scheduled_at,
        )
