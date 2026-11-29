"""The demo pipeline file is valid, and the registration script works against the API."""

from __future__ import annotations

import importlib.util
import sys
from datetime import datetime
from pathlib import Path
from types import ModuleType
from zoneinfo import ZoneInfo

from fastapi.testclient import TestClient

from taskflow.core.registry import TaskRegistry
from taskflow.handlers.registry import validation_context
from taskflow.models import TaskDefinition
from tests.integration.test_api_runs import wait_for_status


def load_script() -> ModuleType:
    # examples/ is not a package: load the script by path, as `python examples/...` does.
    path = Path(__file__).parents[2] / "examples" / "register_demo.py"
    spec = importlib.util.spec_from_file_location("register_demo", path)
    assert spec is not None
    assert spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def test_demo_is_the_scenario_of_the_plan() -> None:
    script = load_script()
    tasks = [
        TaskDefinition.model_validate(t, context=validation_context()) for t in script.load_tasks()
    ]
    registry = TaskRegistry()
    registry.load(tasks)

    root = registry.get("fetch_rates")
    assert root.schedule is not None
    assert (root.schedule.kind, root.schedule.value) == ("cron", "0 9 * * *")
    assert root.deadline == "09:30"
    assert root.retry.max_attempts > 1
    dag = registry.dag
    assert len(tasks) >= 10
    assert len(dag.children["fetch_rates"]) >= 4  # fan-out wider than the worker slots
    assert dag.parents["build_trends"] == {"fetch_history", "clean_usd", "clean_eur"}
    sinks = [t for t, children in dag.children.items() if not children]
    assert sinks == ["send_summary"]


def test_deadline_in_rounds_up_to_a_minute() -> None:
    script = load_script()
    tz = ZoneInfo("Asia/Yekaterinburg")
    assert (
        script.deadline_in(2, "Asia/Yekaterinburg", datetime(2026, 1, 1, 9, 0, 0, tzinfo=tz))
        == "09:02"
    )
    assert (
        script.deadline_in(2, "Asia/Yekaterinburg", datetime(2026, 1, 1, 9, 0, 1, tzinfo=tz))
        == "09:03"
    )
    assert (
        script.deadline_in(5, "Asia/Yekaterinburg", datetime(2026, 1, 1, 23, 58, tzinfo=tz))
        == "00:03"
    )


def test_registration_is_idempotent_and_the_run_finishes(client: TestClient) -> None:
    script = load_script()
    tasks = script.load_tasks()
    # Fast and deterministic for the test: no sleeping, no flakiness.
    for task in tasks:
        if task["handler"] == "sleep":
            task["params"] = {"seconds": 0}
        if task["handler"] == "flaky":
            task["params"] = {"p": 0}

    first = script.register(client, tasks)
    second = script.register(client, tasks)
    run_id = script.trigger(client, "fetch_rates")

    assert first == [f" created {t['id']}" for t in tasks]
    assert second == [f" updated {t['id']}" for t in tasks]
    body = wait_for_status(client, run_id, "SUCCESS")
    assert [t["task_id"] for t in body["tasks"]][-1] == "send_summary"


def test_prune_deletes_tasks_an_older_demo_left_behind(client: TestClient) -> None:
    script = load_script()
    tasks = script.load_tasks()
    root = tasks[0]["id"]
    sleep0 = {"handler": "sleep", "params": {"seconds": 0}}
    # An older demo version: a chain hanging off the root that the file no longer has,
    # plus a task of another pipeline that must survive.
    script.register(client, tasks)
    old = [
        {"id": "old_stats", **sleep0, "depends_on": [root]},
        {"id": "old_leaf", **sleep0, "depends_on": ["old_stats"]},
        {"id": "unrelated", **sleep0, "schedule": {"kind": "cron", "value": "0 3 * * *"}},
    ]
    script.register(client, old)

    report = script.prune(client, tasks)

    assert report == [" deleted old_leaf", " deleted old_stats"]
    ids = {t["id"] for t in client.get("/tasks").json()}
    assert ids == {t["id"] for t in tasks} | {"unrelated"}
