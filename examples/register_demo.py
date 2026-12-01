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

Registration is ``taskflow apply --prune`` (see ``taskflow/cli.py``): idempotent, so the
command can be repeated after editing ``demo_pipeline.json``, and tasks of the demo
pipeline that the file no longer lists are deleted. This script adds what only the demo
needs: runs in a row and a moving deadline. For your own pipeline use
``uv run taskflow apply your_pipeline.json``.
"""

from __future__ import annotations

import argparse
import math
import sys
import time
from collections.abc import Sequence
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo

import httpx

from taskflow.cli import DEFAULT_URL, ApplyError, prepare, prune, register, trigger
from taskflow.cli import load_tasks as load_file

DEMO_FILE = Path(__file__).with_name("demo_pipeline.json")
POLL_SEC = 1.0

__all__ = ["deadline_in", "load_tasks", "main", "prune", "register", "trigger"]


def load_tasks(path: Path = DEMO_FILE) -> list[dict[str, Any]]:
    return load_file(path)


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

    try:
        run(args)
    except ApplyError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    return 0


def run(args: argparse.Namespace) -> None:
    tasks = prepare(load_tasks(args.file))
    root = tasks[0]  # dependencies first: the demo's single root leads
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


if __name__ == "__main__":
    sys.exit(main())
