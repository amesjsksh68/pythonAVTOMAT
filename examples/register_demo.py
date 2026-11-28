"""Register the demo pipeline (PLAN.md section 1) in a running service, in one command.

Run the service, then:

    uv run python examples/register_demo.py            # register (or update) the tasks
    uv run python examples/register_demo.py --trigger  # ...and start a run right away

Idempotent: a task that already exists is updated with PATCH instead of failing with
409, so the command can be repeated after editing ``demo_pipeline.json``. Tasks are
sent in file order, which lists every dependency before its dependents.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import httpx

DEMO_FILE = Path(__file__).with_name("demo_pipeline.json")
DEFAULT_URL = "http://127.0.0.1:8000"


def load_tasks(path: Path = DEMO_FILE) -> list[dict[str, Any]]:
    tasks: list[dict[str, Any]] = json.loads(path.read_text(encoding="utf-8"))
    return tasks


def register(client: httpx.Client, tasks: list[dict[str, Any]]) -> list[str]:
    """Create or update every task; return one line per task saying which happened."""
    report = []
    for task in tasks:
        response = client.post("/tasks", json=task)
        if response.status_code == httpx.codes.CONFLICT:
            changes = {key: value for key, value in task.items() if key != "id"}
            response = client.patch(f"/tasks/{task['id']}", json=changes)
            action = "updated"
        else:
            action = "created"
        if response.is_error:
            raise SystemExit(f"{task['id']}: HTTP {response.status_code} {response.text}")
        report.append(f"{action:>8} {task['id']}")
    return report


def trigger(client: httpx.Client, root: str) -> int:
    response = client.post(f"/tasks/{root}/trigger")
    if response.is_error:
        raise SystemExit(f"trigger {root}: HTTP {response.status_code} {response.text}")
    run_id: int = response.json()["pipeline_run_id"]
    return run_id


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0] if __doc__ else None)
    parser.add_argument("--url", default=DEFAULT_URL, help=f"service URL (default {DEFAULT_URL})")
    parser.add_argument("--file", type=Path, default=DEMO_FILE, help="tasks JSON")
    parser.add_argument("--trigger", action="store_true", help="start a run of the root now")
    args = parser.parse_args(argv)

    tasks = load_tasks(args.file)
    with httpx.Client(base_url=args.url, timeout=10) as client:
        for line in register(client, tasks):
            print(line)
        if args.trigger:
            root = tasks[0]["id"]
            run_id = trigger(client, root)
            print(f"started run #{run_id}: {args.url}/ui?run={run_id}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
