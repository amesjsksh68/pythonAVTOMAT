"""``/pipelines`` and ``/runs``: pipeline runs, their cancellation and run history."""

from __future__ import annotations

from typing import Annotated, Any

from fastapi import APIRouter, Query

from taskflow.api.app import CoreDep
from taskflow.api.schemas import pipeline_view, task_run_view
from taskflow.core.errors import PipelineNotFound
from taskflow.models import RunStatus

router = APIRouter(tags=["runs"])

MAX_LIMIT = 1000


@router.get("/pipelines/{run_id}")
async def get_pipeline(run_id: int, core: CoreDep) -> dict[str, Any]:
    record = await core.repo.get_pipeline_run(run_id)
    if record is None:
        raise PipelineNotFound(run_id)
    return pipeline_view(
        record,
        await core.repo.pipeline_task_runs(run_id),
        core.forecaster.get_forecast(run_id),
    )


@router.post("/pipelines/{run_id}/cancel", status_code=202)
async def cancel_pipeline(run_id: int, core: CoreDep) -> dict[str, Any]:
    """202: running attempts finish first; the run ends CANCELLED after them."""
    record = await core.coordinator.cancel_pipeline(run_id)
    return {"pipeline_run_id": record.id, "status": record.status}


@router.get("/runs")
async def list_runs(
    core: CoreDep,
    task_id: str | None = None,
    status: RunStatus | None = None,
    limit: Annotated[int, Query(ge=1, le=MAX_LIMIT)] = 50,
) -> list[dict[str, Any]]:
    """Task runs, newest first. A bad ``status`` or ``limit`` is a 422 from FastAPI."""
    runs = await core.repo.list_task_runs(task_id=task_id, status=status, limit=limit)
    return [task_run_view(run) for run in runs]
