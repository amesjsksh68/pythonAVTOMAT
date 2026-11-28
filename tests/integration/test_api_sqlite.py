"""The whole service on a SQLite file, across restarts (one TestClient = one process)."""

from __future__ import annotations

import time
from datetime import datetime
from pathlib import Path

from fastapi.testclient import TestClient

from tests.integration.conftest import service, task_body
from tests.integration.test_api_runs import POLL_TIMEOUT, wait_for_status


def iso(text: str) -> datetime:
    return datetime.fromisoformat(text)


def test_tasks_and_history_survive_a_restart(db_path: Path) -> None:
    with service(db_path) as first:
        first.post("/tasks", json=task_body("fetch"))
        first.post("/tasks", json=task_body("stats", ["fetch"]))
        run_id = first.post("/tasks/fetch/trigger").json()["pipeline_run_id"]
        before = wait_for_status(first, run_id, "SUCCESS")

    with service(db_path) as second:
        tasks = second.get("/tasks").json()
        after = second.get(f"/pipelines/{run_id}").json()
        runs = second.get("/runs", params={"task_id": "stats"}).json()
        again = second.post("/tasks/fetch/trigger").json()["pipeline_run_id"]

    assert [t["id"] for t in tasks] == ["fetch", "stats"]
    # Interval roots continue on the grid of their last run (here, the manual trigger).
    next_tick = iso(tasks[0]["next_tick_at"]) - iso(before["started_at"])
    assert next_tick.total_seconds() == 3600
    # Forecast is in-memory only; a restarted service has no state for a finished run.
    assert {k: v for k, v in after.items() if k != "forecast"} == {
        k: v for k, v in before.items() if k != "forecast"
    }
    assert [r["status"] for r in runs] == ["SUCCESS"]
    assert again == run_id + 1  # ids continue from the database


def test_deleted_task_keeps_its_history(db_path: Path) -> None:
    with service(db_path) as client:
        client.post("/tasks", json=task_body("fetch"))
        run_id = client.post("/tasks/fetch/trigger").json()["pipeline_run_id"]
        wait_for_status(client, run_id, "SUCCESS")

        assert client.delete("/tasks/fetch").status_code == 204
        assert client.get("/tasks/fetch").status_code == 404
        assert client.get(f"/pipelines/{run_id}").json()["status"] == "SUCCESS"

    with service(db_path) as client:
        assert client.get("/tasks").json() == []
        assert [r["task_id"] for r in client.get("/runs").json()] == ["fetch"]


def test_run_cut_by_a_restart_finishes_after_it(db_path: Path) -> None:
    with service(db_path) as first:
        first.post("/tasks", json=task_body("fetch"))
        first.post("/tasks", json=task_body("slow", ["fetch"], seconds=0.5))
        run_id = first.post("/tasks/fetch/trigger").json()["pipeline_run_id"]
        wait_for_status_of_task(first, run_id, "slow", "RUNNING")
    # Leaving the block shut the service down with "slow" mid-attempt.

    with service(db_path) as second:
        body = wait_for_status(second, run_id, "SUCCESS")

    tasks = {t["task_id"]: t for t in body["tasks"]}
    slow = tasks["slow"]
    assert slow["attempt"] == 2  # the interrupted attempt counts
    assert slow["error"] is None
    assert iso(slow["started_at"]) >= iso(tasks["fetch"]["finished_at"])
    assert iso(slow["finished_at"]) >= iso(slow["started_at"])
    assert 0.4 <= slow["duration_sec"] < 5  # the second attempt alone, measured monotonically
    assert iso(body["finished_at"]) >= iso(slow["finished_at"])
    assert body["started_at"].endswith("+00:00")


def wait_for_status_of_task(client: TestClient, run_id: int, task_id: str, status: str) -> None:
    deadline = time.monotonic() + POLL_TIMEOUT
    while True:
        tasks = {
            t["task_id"]: t["status"] for t in client.get(f"/pipelines/{run_id}").json()["tasks"]
        }
        if tasks.get(task_id) == status:
            return
        assert time.monotonic() < deadline, f"{task_id} never became {status}: {tasks}"
        time.sleep(0.01)
