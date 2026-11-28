"""API app: lifespan runs the scheduler loop, core errors map to HTTP codes."""

from __future__ import annotations

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from taskflow.api.app import STATUS_BY_ERROR, create_app
from taskflow.config import Settings
from taskflow.core import errors
from taskflow.main import build_core
from taskflow.main import create_app as create_service
from taskflow.models import RunStatus, TaskDefinition


def app_raising(exc: Exception) -> FastAPI:
    app = create_app(build_core())

    @app.get("/boom")
    async def boom() -> None:
        raise exc

    return app


def test_health_is_ok_while_the_loop_runs() -> None:
    with TestClient(create_app(build_core())) as client:
        response = client.get("/health")

    assert response.status_code == 200
    assert response.json() == {"status": "ok"}


def test_health_is_503_without_the_loop() -> None:
    client = TestClient(create_app(build_core()))  # no `with`: lifespan never starts

    response = client.get("/health")

    assert response.status_code == 503
    assert response.json() == {"status": "down"}


def test_shutdown_stops_the_loop() -> None:
    app = create_app(build_core())
    with TestClient(app):
        loop_task = app.state.loop_task

    assert loop_task.done()


@pytest.mark.parametrize(
    ("exc", "status", "body"),
    [
        (errors.TaskNotFound("x1"), 404, {"error": "task_not_found"}),
        (errors.PipelineNotFound(7), 404, {"error": "pipeline_not_found"}),
        (errors.TaskAlreadyExists("x1"), 409, {"error": "task_exists"}),
        (errors.TaskHasDependents("x1", ["y1"]), 409, {"dependents": ["y1"]}),
        (errors.PipelineAlreadyRunning("x1"), 409, {"error": "pipeline_running"}),
        (errors.PipelineAlreadyFinished(7, RunStatus.SUCCESS), 409, {"status": "SUCCESS"}),
        (errors.NotARoot("y1", "x1"), 409, {"root": "x1"}),
        (errors.CycleError(["a1", "b1", "a1"]), 422, {"path": ["a1", "b1", "a1"]}),
        (errors.UnknownDependency("x1", ["zz"]), 422, {"missing": ["zz"]}),
        (errors.PipelineRuleViolation("x1", "why"), 422, {"error": "pipeline_rule"}),
        (errors.InvalidTransition(RunStatus.SUCCESS, RunStatus.RUNNING), 500, {}),
    ],
)
def test_core_errors_map_to_codes(
    exc: errors.TaskflowError, status: int, body: dict[str, object]
) -> None:
    client = TestClient(app_raising(exc))

    response = client.get("/boom")

    assert response.status_code == status
    payload = response.json()
    assert payload["error"] == exc.code
    assert payload["message"] == str(exc)
    assert body.items() <= payload.items()


def test_every_mapped_error_is_a_core_error() -> None:
    assert all(issubclass(cls, errors.TaskflowError) for cls in STATUS_BY_ERROR)


def test_manual_validation_errors_are_422() -> None:
    def invalid() -> Exception:
        try:
            TaskDefinition.model_validate({"id": "X"}, context={"handlers": {}})
        except Exception as exc:
            return exc
        raise AssertionError("expected a validation error")

    client = TestClient(app_raising(invalid()))

    response = client.get("/boom")

    assert response.status_code == 422
    payload = response.json()
    assert payload["error"] == "validation"
    assert {tuple(err["loc"]) for err in payload["detail"]} >= {("id",), ("handler",)}


def test_service_factory_reads_settings(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("TASKFLOW_MAX_CONCURRENT", "7")

    app = create_service()

    assert app.state.core.coordinator.max_concurrent == 7
    assert Settings().max_concurrent == 7
