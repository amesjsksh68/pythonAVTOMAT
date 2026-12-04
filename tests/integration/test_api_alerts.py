"""The running service alerts about a pipeline that fails or is forecast to be late."""

from __future__ import annotations

import time
from datetime import UTC, datetime
from pathlib import Path

from fastapi.testclient import TestClient

from taskflow.api.app import create_app
from taskflow.config import Settings
from taskflow.core.clock import RealClock
from taskflow.main import build_core
from taskflow.storage.sql import sqlite_url
from tests.integration.conftest import task_body
from tests.integration.test_api_runs import wait_for_status


class Inbox:
    def __init__(self) -> None:
        self.messages: list[str] = []

    async def send(self, text: str) -> None:
        self.messages.append(text)


def test_final_failure_and_pipeline_end_reach_the_notifier(tmp_path: Path) -> None:
    inbox = Inbox()
    core = build_core(Settings(db_url=sqlite_url(tmp_path / "t.db")), notifier=inbox)
    with TestClient(create_app(core)) as client:
        client.post(
            "/tasks",
            json=task_body("fetch", handler="flaky", params={"p": 1.0}, retry={"max_attempts": 1}),
        )
        client.post("/tasks", json=task_body("stats", ["fetch"]))
        run_id = client.post("/tasks/fetch/trigger").json()["pipeline_run_id"]
        wait_for_status(client, run_id, "FAILED")
    # Leaving the block stopped the service, which first drained the alert queue.

    assert inbox.messages == [
        f"[FAILED] Задача fetch упала окончательно (прогон #{run_id}, попытка 1): "
        "TransientError: flaky failure (p=1.0)\nПропущены: stats",
        f"[FAILED] Пайплайн fetch (#{run_id}) завершён с ошибками",
    ]


class _ShiftedClock(RealClock):
    """Real time, but the wall clock reads ``wall_at_start`` when it is created."""

    def __init__(self, wall_at_start: float) -> None:
        self._offset = wall_at_start - time.time()

    def wall(self) -> float:
        return super().wall() + self._offset


def test_forecast_past_the_deadline_reaches_the_notifier(tmp_path: Path) -> None:
    # The run starts 10 s before its 09:00 deadline. ``stats`` has no history, so its
    # estimate is timeout / 2 = 30 s and the forecast is late as soon as ``fetch``
    # succeeds. The wiring under test: the deadline the coordinator computes for the
    # run has to reach the forecaster's SLA check.
    start = datetime(2027, 1, 15, 8, 59, 50, tzinfo=UTC).timestamp()
    inbox = Inbox()
    core = build_core(
        Settings(db_url=sqlite_url(tmp_path / "t.db")), clock=_ShiftedClock(start), notifier=inbox
    )
    with TestClient(create_app(core)) as client:
        client.post("/tasks", json=task_body("fetch", deadline="09:00"))
        client.post("/tasks", json=task_body("stats", ["fetch"], timeout=60))
        run_id = client.post("/tasks/fetch/trigger").json()["pipeline_run_id"]
        wait_for_status(client, run_id, "SUCCESS")

    sla = [m for m in inbox.messages if m.startswith("[SLA]")]
    assert len(sla) == 1
    assert sla[0].startswith(f"[SLA] Пайплайн fetch (#{run_id}) может опоздать на ")
    assert "узкое место: stats" in sla[0]
    assert inbox.messages[-1] == f"[SUCCESS] Пайплайн fetch (#{run_id}) завершён успешно"
