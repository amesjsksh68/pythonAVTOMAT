"""``/dag``: JSON and Mermaid, with and without a run's statuses."""

from __future__ import annotations

from fastapi.testclient import TestClient

from tests.integration.conftest import task_body
from tests.integration.test_api_runs import run_diamond


def test_dag_as_json(client: TestClient) -> None:
    client.post("/tasks", json=task_body("fetch"))
    client.post("/tasks", json=task_body("stats", ["fetch"]))

    response = client.get("/dag")

    assert response.status_code == 200
    assert response.json() == {
        "nodes": [
            {"id": "fetch", "handler": "sleep", "root": True},
            {"id": "stats", "handler": "sleep", "root": False},
        ],
        "edges": [{"from": "fetch", "to": "stats"}],
    }


def test_dag_as_json_with_run_statuses(client: TestClient) -> None:
    run = run_diamond(client)

    nodes = client.get("/dag", params={"run_id": run["id"]}).json()["nodes"]

    assert {n["id"]: n["status"] for n in nodes} == dict.fromkeys(
        ["ta", "tb", "tc", "td"], "SUCCESS"
    )


def test_dag_as_mermaid(client: TestClient) -> None:
    run = run_diamond(client)

    plain = client.get("/dag", params={"format": "mermaid"})
    coloured = client.get("/dag", params={"format": "mermaid", "run_id": run["id"]})

    assert plain.status_code == 200
    assert plain.headers["content-type"].startswith("text/plain")
    assert plain.text.startswith("flowchart LR\n")
    assert "  n_ta --> n_tb\n" in plain.text
    assert "class n_td SUCCESS" in coloured.text


def test_empty_dag(client: TestClient) -> None:
    assert client.get("/dag").json() == {"nodes": [], "edges": []}
    assert client.get("/dag", params={"format": "mermaid"}).text == "flowchart LR\n"


def test_unknown_format_is_422_and_unknown_run_is_404(client: TestClient) -> None:
    assert client.get("/dag", params={"format": "svg"}).status_code == 422
    response = client.get("/dag", params={"run_id": 999})
    assert response.status_code == 404
    assert response.json()["error"] == "pipeline_not_found"


def test_ui_page_is_served(client: TestClient) -> None:
    response = client.get("/ui")

    assert response.status_code == 200
    assert response.headers["content-type"].startswith("text/html")
    assert "mermaid" in response.text
    assert "/dag?format=mermaid&run_id=" in response.text
