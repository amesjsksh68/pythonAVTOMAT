"""``/dag``: the dependency graph as JSON or Mermaid, optionally with a run's statuses."""

from __future__ import annotations

from typing import Any, Literal

from fastapi import APIRouter
from fastapi.responses import PlainTextResponse

from taskflow.api.app import Core, CoreDep
from taskflow.api.mermaid import to_mermaid
from taskflow.core.errors import PipelineNotFound
from taskflow.models import RunStatus

router = APIRouter(tags=["dag"])


@router.get("/dag", response_model=None)
async def get_dag(
    core: CoreDep, format: Literal["json", "mermaid"] = "json", run_id: int | None = None
) -> dict[str, Any] | PlainTextResponse:
    """The whole graph. ``run_id`` adds the status of each task in that run."""
    statuses = await _statuses(core, run_id)
    if format == "mermaid":
        return PlainTextResponse(to_mermaid(core.registry.dag, statuses))
    return _as_json(core, statuses)


async def _statuses(core: Core, run_id: int | None) -> dict[str, RunStatus] | None:
    if run_id is None:
        return None
    if await core.repo.get_pipeline_run(run_id) is None:
        raise PipelineNotFound(run_id)
    return {run.task_id: run.status for run in await core.repo.pipeline_task_runs(run_id)}


def _as_json(core: Core, statuses: dict[str, RunStatus] | None) -> dict[str, Any]:
    dag = core.registry.dag
    nodes = []
    for task in core.registry.all():
        node: dict[str, Any] = {
            "id": task.id,
            "handler": task.handler,
            "root": task.schedule is not None,
        }
        if statuses is not None:
            node["status"] = statuses.get(task.id)
        nodes.append(node)
    edges = [
        {"from": parent, "to": child}
        for parent in sorted(dag.children)
        for child in sorted(dag.children[parent])
    ]
    return {"nodes": nodes, "edges": edges}
