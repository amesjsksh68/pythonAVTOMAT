"""The running service alerts about a pipeline that fails."""

from __future__ import annotations

from pathlib import Path

from fastapi.testclient import TestClient

from taskflow.api.app import create_app
from taskflow.config import Settings
from taskflow.main import build_core
from tests.integration.conftest import task_body
from tests.integration.test_api_runs import wait_for_status


class Inbox:
    def __init__(self) -> None:
        self.messages: list[str] = []

    async def send(self, text: str) -> None:
        self.messages.append(text)


def test_final_failure_and_pipeline_end_reach_the_notifier(tmp_path: Path) -> None:
    inbox = Inbox()
    core = build_core(Settings(db_path=str(tmp_path / "t.db")), notifier=inbox)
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
