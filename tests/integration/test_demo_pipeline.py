"""The demo pipeline file is valid, and the registration script works against the API."""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path
from types import ModuleType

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
    assert dag.children["fetch_rates"] == {"compute_stats", "build_report"}
    assert dag.parents["send_summary"] == {"compute_stats", "build_report"}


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
