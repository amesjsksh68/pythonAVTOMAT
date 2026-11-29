"""Register the demo pipeline (PLAN.md section 1) in a running service, in one command.

Run the service, then:

    uv run python examples/register_demo.py            # register (or update) the tasks
    uv run python examples/register_demo.py --trigger  # ...and start a run right away
    uv run python examples/register_demo.py --runs 6   # ...and run it 6 times in a row

``--runs`` starts each run after the previous one has finished and waits for it: that
is how the history the forecast learns from builds up (Monte Carlo needs at least five
successful runs of every task). ``--deadline-in M`` moves the root's deadline to M
minutes after each start, so the chance of meeting it is not a trivial 100 % (the
file's 09:30 is many hours away for a manual run).

Idempotent: a task that already exists is updated with PATCH instead of failing with
409, so the command can be repeated after editing ``demo_pipeline.json``. Tasks are
sent in file order, which lists every dependency before its dependents. Tasks of the
demo pipeline that the file no longer lists (from an older version of it) are deleted.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from collections.abc import Sequence
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo

import httpx

DEMO_FILE = Path(__file__).with_name("demo_pipeline.json")
DEFAULT_URL = "http://127.0.0.1:8000"
POLL_SEC = 1.0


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


def prune(client: httpx.Client, tasks: list[dict[str, Any]]) -> list[str]:
    """Delete tasks of the demo pipeline that the file no longer lists.

    Only descendants of the file's root are touched, so unrelated tasks in the same
    service stay. Leaves go first: a task with dependents cannot be deleted (409).
    """
    keep = {task["id"] for task in tasks}
    response = client.get("/tasks")
    if response.is_error:
        raise SystemExit(f"list tasks: HTTP {response.status_code} {response.text}")
    parents = {t["id"]: set(t["depends_on"]) for t in response.json()}
    pipeline = {tasks[0]["id"]}
    while grown := {t for t, ps in parents.items() if ps & pipeline} - pipeline:
        pipeline |= grown
    stale = pipeline - keep
    report = []
    while stale:
        leaves = {t for t in stale if not any(t in parents[o] for o in stale - {t})}
        for task_id in sorted(leaves):
            response = client.delete(f"/tasks/{task_id}")
            if response.is_error:
                raise SystemExit(f"{task_id}: HTTP {response.status_code} {response.text}")
            report.append(f"{'deleted':>8} {task_id}")
        stale -= leaves
    return report


def trigger(client: httpx.Client, root: str) -> int:
    response = client.post(f"/tasks/{root}/trigger")
    if response.is_error:
        raise SystemExit(f"trigger {root}: HTTP {response.status_code} {response.text}")
    run_id: int = response.json()["pipeline_run_id"]
    return run_id


def deadline_in(minutes: int, timezone: str, now: datetime | None = None) -> str:
    """``HH:MM`` in ``timezone`` at least ``minutes`` from now, rounded up to a minute."""
    local = (now or datetime.now(ZoneInfo(timezone))).astimezone(ZoneInfo(timezone))
    due = local + timedelta(minutes=minutes)
    if due.second or due.microsecond:
        due = due.replace(second=0, microsecond=0) + timedelta(minutes=1)
    return due.strftime("%H:%M")


def set_deadline(client: httpx.Client, root: dict[str, Any], minutes: int) -> str:
    timezone = (root.get("schedule") or {}).get("timezone", "UTC")
    hhmm = deadline_in(minutes, timezone)
    response = client.patch(f"/tasks/{root['id']}", json={"deadline": hhmm})
    if response.is_error:
        raise SystemExit(f"deadline {root['id']}: HTTP {response.status_code} {response.text}")
    return hhmm


def wait_finished(client: httpx.Client, run_id: int) -> dict[str, Any]:
    """Poll the run until it leaves RUNNING; return its final body."""
    while True:
        body: dict[str, Any] = client.get(f"/pipelines/{run_id}").json()
        if body["status"] != "RUNNING":
            return body
        time.sleep(POLL_SEC)


def describe(body: dict[str, Any]) -> str:
    started = datetime.fromisoformat(body["started_at"])
    finished = datetime.fromisoformat(body["finished_at"]) if body["finished_at"] else None
    took = f"{math.ceil((finished - started).total_seconds())} s" if finished else "?"
    return f"run #{body['id']}: {body['status']} in {took}"


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0] if __doc__ else None)
    parser.add_argument("--url", default=DEFAULT_URL, help=f"service URL (default {DEFAULT_URL})")
    parser.add_argument("--file", type=Path, default=DEMO_FILE, help="tasks JSON")
    parser.add_argument("--trigger", action="store_true", help="start a run of the root now")
    parser.add_argument(
        "--runs", type=int, default=0, metavar="N", help="run the pipeline N times in a row"
    )
    parser.add_argument(
        "--deadline-in",
        type=int,
        metavar="M",
        help="before each start, set the root's deadline M minutes ahead",
    )
    args = parser.parse_args(argv)

    tasks = load_tasks(args.file)
    root = tasks[0]
    with httpx.Client(base_url=args.url, timeout=10) as client:
        for line in register(client, tasks) + prune(client, tasks):
            print(line)
        runs = max(args.runs, 1 if args.trigger else 0)
        for i in range(runs):
            if args.deadline_in is not None:
                print(f"deadline {set_deadline(client, root, args.deadline_in)}")
            run_id = trigger(client, root["id"])
            print(f"started run #{run_id}: {args.url}/ui?run={run_id}")
            if args.runs:
                print(f"[{i + 1}/{runs}] {describe(wait_finished(client, run_id))}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
