"""``/tasks``: every response code of PLAN.md 5.11 for task routes."""

from __future__ import annotations

from typing import Any

import pytest
from fastapi.testclient import TestClient

from tests.integration.conftest import task_body


def register_diamond(client: TestClient) -> None:
    for body in [
        task_body("ta"),
        task_body("tb", ["ta"]),
        task_body("tc", ["ta"]),
        task_body("td", ["tb", "tc"]),
    ]:
        assert client.post("/tasks", json=body).status_code == 201


def test_create_returns_201_with_definition_and_next_tick(client: TestClient) -> None:
    response = client.post("/tasks", json=task_body("fetch", timeout=5))

    assert response.status_code == 201
    body = response.json()
    assert (body["id"], body["handler"], body["timeout"]) == ("fetch", "sleep", 5.0)
    assert body["retry"] == {"max_attempts": 3, "base_delay": 5.0, "max_delay": 300.0}
    assert body["next_tick_at"].endswith("+00:00")


def test_dependent_task_has_no_tick(client: TestClient) -> None:
    register_diamond(client)

    assert client.get("/tasks/tb").json()["next_tick_at"] is None


def test_duplicate_id_is_409(client: TestClient) -> None:
    client.post("/tasks", json=task_body("fetch"))

    response = client.post("/tasks", json=task_body("fetch"))

    assert response.status_code == 409
    assert response.json()["error"] == "task_exists"


@pytest.mark.parametrize(
    ("override", "field"),
    [
        ({"handler": "rm_rf"}, "handler"),
        ({"params": {"seconds": -1}}, "params"),
        ({"schedule": {"kind": "cron", "value": "0 9 * *"}}, "schedule"),
        ({"id": "Bad-Id"}, "id"),
        ({"timout": 5}, "timout"),
    ],
)
def test_invalid_definition_is_422(
    client: TestClient, override: dict[str, Any], field: str
) -> None:
    response = client.post("/tasks", json={**task_body("fetch"), **override})

    assert response.status_code == 422
    body = response.json()
    assert body["error"] == "validation"
    assert any(field in map(str, err["loc"]) or field in err["msg"] for err in body["detail"])


def test_unknown_dependency_is_422(client: TestClient) -> None:
    response = client.post("/tasks", json=task_body("tb", ["nope"]))

    assert response.status_code == 422
    assert response.json() | {"message": ""} == {
        "error": "unknown_dependency",
        "message": "",
        "task_id": "tb",
        "missing": ["nope"],
    }


def test_self_loop_is_422_cycle(client: TestClient) -> None:
    register_diamond(client)

    response = client.post("/tasks", json=task_body("te", ["ta", "te"]))

    assert response.status_code == 422
    assert response.json()["error"] == "cycle"
    assert response.json()["path"] == ["te", "te"]


def test_pipeline_rule_violation_is_422(client: TestClient) -> None:
    response = client.post("/tasks", json={**task_body("lonely"), "schedule": None})

    assert response.status_code == 422
    assert response.json()["error"] == "pipeline_rule"


def test_list_and_get(client: TestClient) -> None:
    register_diamond(client)

    listed = client.get("/tasks")
    one = client.get("/tasks/tc")

    assert listed.status_code == 200
    assert [t["id"] for t in listed.json()] == ["ta", "tb", "tc", "td"]
    assert one.status_code == 200
    assert one.json()["depends_on"] == ["ta"]


def test_get_unknown_is_404(client: TestClient) -> None:
    response = client.get("/tasks/nope")

    assert response.status_code == 404
    assert response.json()["error"] == "task_not_found"


def test_patch_changes_given_fields_only(client: TestClient) -> None:
    register_diamond(client)

    response = client.patch("/tasks/tb", json={"timeout": 9, "params": {"seconds": 1}})

    assert response.status_code == 200
    body = response.json()
    assert (body["timeout"], body["params"], body["depends_on"]) == (9.0, {"seconds": 1}, ["ta"])
    assert client.get("/tasks/tb").json()["timeout"] == 9.0


def test_patch_unknown_is_404(client: TestClient) -> None:
    assert client.patch("/tasks/nope", json={"timeout": 9}).status_code == 404


def test_patch_creating_a_cycle_is_422_and_changes_nothing(client: TestClient) -> None:
    register_diamond(client)

    response = client.patch("/tasks/tb", json={"depends_on": ["ta", "td"]})

    assert response.status_code == 422
    assert response.json()["path"] == ["tb", "td", "tb"]
    assert client.get("/tasks/tb").json()["depends_on"] == ["ta"]


@pytest.mark.parametrize("payload", [{"id": "other"}, {"timeout": -1}, {"retries": 3}])
def test_invalid_patch_is_422(client: TestClient, payload: dict[str, Any]) -> None:
    register_diamond(client)

    assert client.patch("/tasks/tb", json=payload).status_code == 422


def test_delete_leaf_is_204(client: TestClient) -> None:
    register_diamond(client)

    response = client.delete("/tasks/td")

    assert response.status_code == 204
    assert response.content == b""
    assert client.get("/tasks/td").status_code == 404


def test_delete_unknown_is_404(client: TestClient) -> None:
    assert client.delete("/tasks/nope").status_code == 404


def test_delete_with_dependents_is_409(client: TestClient) -> None:
    register_diamond(client)

    response = client.delete("/tasks/ta")

    assert response.status_code == 409
    assert response.json()["dependents"] == ["tb", "tc"]


def test_trigger_is_202_with_run_id(client: TestClient) -> None:
    register_diamond(client)

    response = client.post("/tasks/ta/trigger")

    assert response.status_code == 202
    assert response.json()["pipeline_run_id"] == 1
    assert response.json()["started_at"].endswith("+00:00")


def test_trigger_unknown_is_404(client: TestClient) -> None:
    assert client.post("/tasks/nope/trigger").status_code == 404


def test_trigger_while_running_is_409(client: TestClient) -> None:
    client.post("/tasks", json=task_body("slow", seconds=30))
    assert client.post("/tasks/slow/trigger").status_code == 202

    response = client.post("/tasks/slow/trigger")

    assert response.status_code == 409
    assert response.json()["error"] == "pipeline_running"


def test_trigger_of_a_dependent_task_is_409(client: TestClient) -> None:
    register_diamond(client)

    response = client.post("/tasks/tb/trigger")

    assert response.status_code == 409
    assert response.json() | {"message": ""} == {"error": "not_root", "message": "", "root": "ta"}
