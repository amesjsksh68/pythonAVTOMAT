"""``/pipelines`` and ``/runs``: every response code of PLAN.md 5.11 for run routes.

These run the real service (RealClock, real executor) in TestClient's event loop, so
pipelines of ``sleep(0)`` tasks finish in milliseconds; ``wait_for_status`` polls.
"""

from __future__ import annotations

import time
from pathlib import Path
from typing import Any

import pytest
from fastapi.testclient import TestClient

from taskflow.api.app import create_app
from taskflow.api.schemas import pipeline_view, to_iso
from taskflow.config import Settings
from taskflow.core.forecast.forecaster import PipelineForecast
from taskflow.main import build_core
from taskflow.models import PipelineRun, RunStatus, TaskRun
from taskflow.storage.sql import sqlite_url
from tests.integration.conftest import task_body

POLL_TIMEOUT = 5.0


def wait_for_status(client: TestClient, run_id: int, status: str) -> dict[str, Any]:
    deadline = time.monotonic() + POLL_TIMEOUT
    while True:
        body: dict[str, Any] = client.get(f"/pipelines/{run_id}").json()
        if body["status"] == status:
            return body
        assert time.monotonic() < deadline, f"run {run_id} stuck in {body['status']}"
        time.sleep(0.01)


def run_diamond(client: TestClient) -> dict[str, Any]:
    for body in [
        task_body("ta"),
        task_body("tb", ["ta"]),
        task_body("tc", ["ta"]),
        task_body("td", ["tb", "tc"]),
    ]:
        client.post("/tasks", json=body)
    run_id = client.post("/tasks/ta/trigger").json()["pipeline_run_id"]
    return wait_for_status(client, run_id, "SUCCESS")


def test_get_pipeline_shows_run_and_its_tasks(client: TestClient) -> None:
    body = run_diamond(client)

    assert (body["id"], body["root_task"], body["deadline_at"]) == (1, "ta", None)
    assert body["started_at"].endswith("+00:00")
    assert body["finished_at"].endswith("+00:00")
    tasks = {t["task_id"]: t for t in body["tasks"]}
    assert list(tasks) == ["ta", "tb", "tc", "td"]
    assert {t["status"] for t in tasks.values()} == {"SUCCESS"}
    assert tasks["td"]["attempt"] == 1
    assert tasks["td"]["started_at"].endswith("+00:00")
    assert tasks["td"]["duration_sec"] >= 0


def test_get_unknown_pipeline_is_404(client: TestClient) -> None:
    response = client.get("/pipelines/999")

    assert response.status_code == 404
    assert response.json()["error"] == "pipeline_not_found"


def test_cancel_running_pipeline_is_202(client: TestClient) -> None:
    client.post("/tasks", json=task_body("slow", seconds=30))
    client.post("/tasks", json=task_body("after", ["slow"]))
    run_id = client.post("/tasks/slow/trigger").json()["pipeline_run_id"]

    response = client.post(f"/pipelines/{run_id}/cancel")

    assert response.status_code == 202
    assert response.json() == {"pipeline_run_id": run_id, "status": "RUNNING"}
    tasks = {t["task_id"]: t["status"] for t in client.get(f"/pipelines/{run_id}").json()["tasks"]}
    assert tasks == {"slow": "RUNNING", "after": "CANCELLED"}


def test_cancel_unknown_pipeline_is_404(client: TestClient) -> None:
    assert client.post("/pipelines/999/cancel").status_code == 404


def test_cancel_finished_pipeline_is_409(client: TestClient) -> None:
    run_diamond(client)

    response = client.post("/pipelines/1/cancel")

    assert response.status_code == 409
    assert response.json()["error"] == "pipeline_finished"
    assert response.json()["status"] == "SUCCESS"


def test_runs_are_listed_newest_first_with_filters(client: TestClient) -> None:
    run_diamond(client)

    everything = client.get("/runs")
    only_tb = client.get("/runs", params={"task_id": "tb"})
    limited = client.get("/runs", params={"limit": 2, "status": "SUCCESS"})
    none_failed = client.get("/runs", params={"status": "FAILED"})

    assert everything.status_code == 200
    ids = [r["id"] for r in everything.json()]
    assert ids == sorted(ids, reverse=True)
    assert len(ids) == 4
    assert [r["task_id"] for r in only_tb.json()] == ["tb"]
    assert len(limited.json()) == 2
    assert none_failed.json() == []


@pytest.mark.parametrize(
    "params", [{"status": "DONE"}, {"limit": 0}, {"limit": 5000}, {"limit": "many"}]
)
def test_bad_run_filters_are_422(client: TestClient, params: dict[str, Any]) -> None:
    assert client.get("/runs", params=params).status_code == 422


@pytest.mark.parametrize(("trials", "has_mc"), [(200, True), (0, False)])
def test_monte_carlo_fields_follow_the_setting(db_path: Path, trials: int, has_mc: bool) -> None:
    settings = Settings(db_url=sqlite_url(db_path), forecast_mc_trials=trials)
    with TestClient(create_app(build_core(settings))) as client:
        forecast = run_diamond(client)["forecast"]

    # The run is over, so with Monte Carlo every trial agrees on the actual finish.
    assert (forecast["p50_at"] is not None) is has_mc
    assert (forecast["p90_at"] is not None) is has_mc
    if has_mc:
        assert forecast["p50_at"] == forecast["p90_at"] == forecast["finish_at"]


def test_pipeline_view_carries_the_per_task_forecast() -> None:
    record = PipelineRun(id=1, root_task="ta", status=RunStatus.RUNNING, started_at=0.0)
    runs = [
        TaskRun(id=1, pipeline_run_id=1, task_id="ta", status=RunStatus.SUCCESS, scheduled_at=0.0),
        TaskRun(id=2, pipeline_run_id=1, task_id="tb", status=RunStatus.RUNNING, scheduled_at=5.0),
    ]
    forecast = PipelineForecast(
        finish_at=40.0,
        cpm_finish_at=40.0,
        critical_path=["ta", "tb", "td"],
        bottleneck="tb",
        confidence="high",
        preliminary=False,
        task_finish_at={"td": 40.0, "tb": 20.0},
        task_start_at={"td": 20.0},
    )

    body = pipeline_view(record, runs, forecast)

    rows = {t["task_id"]: t for t in body["tasks"]}
    assert rows["ta"]["expected_finish_at"] is None  # finished: no forecast
    assert rows["tb"]["expected_finish_at"] == to_iso(20.0)
    # td has no run yet (waiting for tb), so only the forecast lists it; earliest first.
    assert body["forecast"]["tasks"] == {
        "tb": {"expected_start_at": None, "expected_finish_at": to_iso(20.0)},
        "td": {"expected_start_at": to_iso(20.0), "expected_finish_at": to_iso(40.0)},
    }
    assert pipeline_view(record, runs)["tasks"][1]["expected_finish_at"] is None
