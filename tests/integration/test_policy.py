"""The configured policy decides the start order in the running service."""

from __future__ import annotations

from datetime import datetime
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from taskflow.api.app import create_app
from taskflow.config import Settings
from taskflow.main import build_core
from taskflow.storage.sql import sqlite_url
from tests.integration.conftest import task_body
from tests.integration.test_api_runs import wait_for_status

# fetch -> aside, bside (timeout 2) and fetch -> long -> tail (timeout 60). Without
# history an estimate is timeout / 2, so the bottom levels are aside = bside = 1,
# tail = 30, long = 60. Children become ready in sorted order: aside, bside, long.
TASKS = [
    task_body("fetch", seconds=0.01),
    task_body("aside", ["fetch"], seconds=0.01, timeout=2),
    task_body("bside", ["fetch"], seconds=0.01, timeout=2),
    task_body("long", ["fetch"], seconds=0.01, timeout=60),
    task_body("tail", ["long"], seconds=0.01, timeout=60),
]


@pytest.mark.parametrize(
    ("policy", "expected"),
    [
        # Readiness order; tail becomes ready last of all.
        ("fifo", ["fetch", "aside", "bside", "long", "tail"]),
        # The long chain first. When long ends, its slot is refilled at once with
        # aside (already waiting), before tail is ready; tail (30) then beats bside (1).
        ("lcpf", ["fetch", "long", "aside", "tail", "bside"]),
    ],
)
def test_one_slot_runs_tasks_in_the_policy_order(
    tmp_path: Path, policy: str, expected: list[str]
) -> None:
    settings = Settings(max_concurrent=1, policy=policy, db_url=sqlite_url(tmp_path / "t.db"))  # type: ignore[arg-type]
    with TestClient(create_app(build_core(settings))) as client:
        for body in TASKS:
            assert client.post("/tasks", json=body).status_code == 201
        run_id = client.post("/tasks/fetch/trigger").json()["pipeline_run_id"]
        body = wait_for_status(client, run_id, "SUCCESS")

    tasks = sorted(body["tasks"], key=lambda t: datetime.fromisoformat(t["started_at"]))
    assert [t["task_id"] for t in tasks] == expected
