"""``taskflow apply``: the file is validated whole, ordered, and made the truth."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest
from fastapi.testclient import TestClient

from taskflow import cli
from tests.integration.conftest import task_body
from tests.integration.test_api_runs import wait_for_status


def pipeline() -> list[dict[str, Any]]:
    """root -> load -> report, listed out of order on purpose."""
    return [
        task_body("report", ["load"]),
        task_body("load", ["root"]),
        task_body("root", deadline="09:30"),
    ]


def ids(lines: list[dict[str, Any]]) -> list[str]:
    return [t["id"] for t in lines]


def test_prepare_orders_dependencies_first_and_fills_defaults() -> None:
    tasks = cli.prepare(pipeline())

    assert ids(tasks) == ["root", "load", "report"]
    assert tasks[1]["retry"] == {"max_attempts": 3, "base_delay": 5.0, "max_delay": 300.0}
    assert tasks[1]["deadline"] is None


def test_prepare_keeps_an_ordered_file_as_is() -> None:
    ordered = [task_body("root"), task_body("extract", ["root"]), task_body("load", ["root"])]
    assert ids(cli.prepare(ordered)) == ["root", "extract", "load"]


def test_dependency_outside_the_file_is_allowed() -> None:
    assert ids(cli.prepare([task_body("extra", ["existing"])])) == ["extra"]


def test_prepare_reports_every_invalid_task() -> None:
    bad = [
        task_body("ok"),
        {**task_body("one"), "handler": "nope"},
        {**task_body("two"), "timout": 5},
    ]
    with pytest.raises(cli.ApplyError) as info:
        cli.prepare(bad)
    message = str(info.value)
    assert "one: handler" in message
    assert "two: timout" in message
    assert "ok:" not in message


def test_prepare_rejects_duplicates_and_cycles() -> None:
    with pytest.raises(cli.ApplyError, match="duplicate ids in the file: root"):
        cli.prepare([task_body("root"), task_body("root")])
    with pytest.raises(cli.ApplyError, match="cycle among: load, report"):
        cli.prepare(
            [task_body("root"), task_body("load", ["report"]), task_body("report", ["load"])]
        )


def test_apply_creates_then_updates_and_triggers(client: TestClient) -> None:
    tasks = cli.prepare(pipeline())

    first = cli.apply(client, tasks)
    second = cli.apply(client, tasks, start=True)

    assert first == [" created root", " created load", " created report"]
    assert second[:3] == [" updated root", " updated load", " updated report"]
    assert second[3].startswith("started run #")
    run_id = int(second[3].split("#")[1].split()[0])
    wait_for_status(client, run_id, "SUCCESS")


def test_field_removed_from_the_file_goes_back_to_default(client: TestClient) -> None:
    cli.apply(client, cli.prepare(pipeline()))
    edited = [t for t in pipeline() if t["id"] != "root"] + [task_body("root")]

    cli.apply(client, cli.prepare(edited))

    assert client.get("/tasks/root").json()["deadline"] is None


def test_prune_only_on_request_and_only_within_the_files_pipelines(
    client: TestClient,
) -> None:
    cli.apply(client, cli.prepare(pipeline()))
    cli.register(client, [task_body("other"), task_body("other_child", ["other"])])
    shorter = cli.prepare([task_body("root"), task_body("load", ["root"])])

    assert cli.apply(client, shorter) == [" updated root", " updated load"]
    assert "report" in {t["id"] for t in client.get("/tasks").json()}

    report = cli.apply(client, shorter, prune_stale=True)

    assert report[-1] == " deleted report"
    assert {t["id"] for t in client.get("/tasks").json()} == {
        "root",
        "load",
        "other",
        "other_child",
    }


def test_service_refusal_is_an_apply_error(client: TestClient) -> None:
    # Valid locally (the dependency may exist in the service), refused by it.
    with pytest.raises(cli.ApplyError, match="orphan: HTTP 4"):
        cli.apply(client, cli.prepare([task_body("orphan", ["missing"])]))


def test_main_check_validates_without_a_service(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    path = tmp_path / "p.json"
    path.write_text(json.dumps(pipeline()), encoding="utf-8")

    assert cli.main(["apply", str(path), "--check"]) == 0
    assert capsys.readouterr().out.strip() == "ok: 3 tasks, roots: root"


def test_main_reports_a_bad_file(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    path = tmp_path / "p.json"
    path.write_text('{"id": "root"}', encoding="utf-8")

    assert cli.main(["apply", str(path), "--check"]) == 1
    assert "expected a JSON list" in capsys.readouterr().err


def test_demo_file_passes_the_check(capsys: pytest.CaptureFixture[str]) -> None:
    demo = Path(__file__).parents[2] / "examples" / "demo_pipeline.json"
    assert cli.main(["apply", str(demo), "--check"]) == 0
    assert "roots: fetch_rates" in capsys.readouterr().out
