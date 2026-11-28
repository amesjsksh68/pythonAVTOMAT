"""``/tasks``: register, inspect, change, delete and trigger tasks.

Bodies arrive as plain dicts and are validated by hand: ``TaskDefinition`` needs the
handler registry in its validation context, which FastAPI's own body parsing cannot
pass. Validation errors become 422 in ``app._validation_error``; refusals of the core
(cycle, duplicate id, ...) map to codes in ``app.STATUS_BY_ERROR``.
"""

from __future__ import annotations

from typing import Annotated, Any

from fastapi import APIRouter, Body
from fastapi.exceptions import RequestValidationError

from taskflow.api.app import CoreDep
from taskflow.api.schemas import task_view, to_iso
from taskflow.models import TaskDefinition

router = APIRouter(prefix="/tasks", tags=["tasks"])

Payload = Annotated[dict[str, Any], Body()]


@router.post("", status_code=201)
async def create_task(payload: Payload, core: CoreDep) -> dict[str, Any]:
    task = TaskDefinition.model_validate(payload, context=core.validation_context)
    await core.coordinator.add_task(task)
    return task_view(task, core.coordinator, core.forecaster)


@router.get("")
async def list_tasks(core: CoreDep) -> list[dict[str, Any]]:
    return [task_view(task, core.coordinator, core.forecaster) for task in core.registry.all()]


@router.get("/{task_id}")
async def get_task(task_id: str, core: CoreDep) -> dict[str, Any]:
    return task_view(core.registry.get(task_id), core.coordinator, core.forecaster)


@router.patch("/{task_id}")
async def update_task(task_id: str, payload: Payload, core: CoreDep) -> dict[str, Any]:
    """Top-level merge: given fields replace the stored ones (``params`` as a whole)."""
    if payload.get("id", task_id) != task_id:
        raise RequestValidationError(
            [{"loc": ("body", "id"), "msg": "id cannot be changed", "type": "value_error"}]
        )
    merged = {**core.registry.get(task_id).model_dump(), **payload}
    task = TaskDefinition.model_validate(merged, context=core.validation_context)
    await core.coordinator.replace_task(task)
    return task_view(task, core.coordinator, core.forecaster)


@router.delete("/{task_id}", status_code=204)
async def delete_task(task_id: str, core: CoreDep) -> None:
    await core.coordinator.remove_task(task_id)


@router.post("/{task_id}/trigger", status_code=202)
async def trigger_task(task_id: str, core: CoreDep) -> dict[str, Any]:
    """Start a run of the pipeline rooted at ``task_id`` now. 202: it runs on."""
    record = await core.coordinator.start_pipeline(task_id)
    return {"pipeline_run_id": record.id, "started_at": to_iso(record.started_at)}
