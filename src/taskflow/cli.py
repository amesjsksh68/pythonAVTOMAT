"""``taskflow apply``: bring a running service in line with a pipeline file.

    uv run taskflow apply my_pipeline.json                 # create or update the tasks
    uv run taskflow apply my_pipeline.json --prune         # ...and delete dropped ones
    uv run taskflow apply my_pipeline.json --trigger       # ...and start a run now

The file is a JSON list of task definitions, the same bodies ``POST /tasks`` takes. Order
does not matter: tasks are sent dependencies first. A dependency may also be a task that
already exists in the service and is not in the file.

The file is the truth for the tasks it lists. The whole file is validated before the
first request, so a typo fails before anything changes. An existing task is replaced
entirely: a field removed from the file goes back to its default, unlike a plain
``PATCH``, which keeps it. ``--prune`` also deletes tasks hanging off the file's roots
(tasks without ``depends_on``) that the file no longer lists; other pipelines in the
service are never touched.

Not atomic across tasks: if the service refuses one (say, a pipeline rule), the tasks
before it are already applied. Fix the file and run the command again; it is idempotent.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import httpx
from pydantic import ValidationError

from taskflow.handlers import builtin  # noqa: F401  (registers built-in handlers)
from taskflow.handlers.registry import validation_context
from taskflow.models import TaskDefinition

DEFAULT_URL = "http://127.0.0.1:8000"

type Task = dict[str, Any]


class ApplyError(Exception):
    """The file is invalid or the service refused a request; the message says which."""


def load_tasks(path: Path) -> list[Task]:
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ApplyError(f"{path}: {exc}") from exc
    if not isinstance(data, list) or not all(isinstance(t, dict) for t in data):
        raise ApplyError(f"{path}: expected a JSON list of task objects")
    return data


def prepare(tasks: list[Task]) -> list[Task]:
    """Validate every task and return full bodies, dependencies first.

    Full bodies (every field, defaults included) are what makes an update replace the
    stored task instead of merging into it. Raises ``ApplyError`` listing every invalid
    task, a duplicate id or a cycle within the file.
    """
    context = validation_context()
    bodies: list[Task] = []
    errors: list[str] = []
    for i, raw in enumerate(tasks):
        try:
            task = TaskDefinition.model_validate(raw, context=context)
        except ValidationError as exc:
            name = raw.get("id", f"#{i + 1}")
            details = "; ".join(
                f"{'.'.join(map(str, e['loc'])) or '-'}: {e['msg']}" for e in exc.errors()
            )
            errors.append(f"{name}: {details}")
            continue
        bodies.append(task.model_dump(mode="json"))
    if errors:
        raise ApplyError("invalid tasks:\n  " + "\n  ".join(errors))

    counts = Counter(b["id"] for b in bodies)
    if duplicates := sorted(task_id for task_id, n in counts.items() if n > 1):
        raise ApplyError(f"duplicate ids in the file: {', '.join(duplicates)}")
    return _dependencies_first(bodies)


def _dependencies_first(bodies: list[Task]) -> list[Task]:
    """Stable topological order: a file already in order comes back unchanged."""
    in_file = {b["id"] for b in bodies}
    done: set[str] = set()
    ordered: list[Task] = []
    pending = bodies
    while pending:
        rest = []
        for body in pending:
            if all(d in done or d not in in_file for d in body["depends_on"]):
                ordered.append(body)
                done.add(body["id"])
            else:
                rest.append(body)
        if len(rest) == len(pending):
            raise ApplyError(f"dependency cycle among: {', '.join(b['id'] for b in rest)}")
        pending = rest
    return ordered


def roots(tasks: list[Task]) -> list[str]:
    """Ids of the file's tasks without dependencies: the pipelines it defines."""
    return [t["id"] for t in tasks if not t.get("depends_on")]


def _check(response: httpx.Response, what: str) -> httpx.Response:
    if response.is_error:
        raise ApplyError(f"{what}: HTTP {response.status_code} {response.text}")
    return response


def register(client: httpx.Client, tasks: list[Task]) -> list[str]:
    """Create or update every task, in the given order; one report line per task."""
    report = []
    for task in tasks:
        response = client.post("/tasks", json=task)
        if response.status_code == httpx.codes.CONFLICT:
            changes = {key: value for key, value in task.items() if key != "id"}
            response = client.patch(f"/tasks/{task['id']}", json=changes)
            action = "updated"
        else:
            action = "created"
        _check(response, task["id"])
        report.append(f"{action:>8} {task['id']}")
    return report


def prune(client: httpx.Client, tasks: list[Task]) -> list[str]:
    """Delete tasks hanging off the file's roots that the file no longer lists.

    Only descendants of those roots are touched, so other pipelines stay. Leaves go
    first: a task with dependents cannot be deleted (409).
    """
    keep = {task["id"] for task in tasks}
    parents = {
        t["id"]: set(t["depends_on"]) for t in _check(client.get("/tasks"), "list tasks").json()
    }
    pipeline = set(roots(tasks)) & parents.keys()
    while grown := {t for t, ps in parents.items() if ps & pipeline} - pipeline:
        pipeline |= grown
    stale = pipeline - keep
    report = []
    while stale:
        leaves = {t for t in stale if not any(t in parents[o] for o in stale - {t})}
        for task_id in sorted(leaves):
            _check(client.delete(f"/tasks/{task_id}"), task_id)
            report.append(f"{'deleted':>8} {task_id}")
        stale -= leaves
    return report


def trigger(client: httpx.Client, root: str) -> int:
    response = _check(client.post(f"/tasks/{root}/trigger"), f"trigger {root}")
    run_id: int = response.json()["pipeline_run_id"]
    return run_id


def apply(
    client: httpx.Client, tasks: list[Task], *, prune_stale: bool = False, start: bool = False
) -> list[str]:
    """Register ``tasks`` (already prepared), optionally prune and trigger; report lines."""
    report = register(client, tasks)
    if prune_stale:
        report += prune(client, tasks)
    if start:
        base = str(client.base_url).rstrip("/")
        for root in roots(tasks):
            run_id = trigger(client, root)
            report.append(f"started run #{run_id} of {root}: {base}/ui?run={run_id}")
    return report


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="taskflow", description="Taskflow command line.")
    commands = parser.add_subparsers(dest="command", required=True)
    cmd = commands.add_parser(
        "apply", help="create or update the tasks of a pipeline file in a running service"
    )
    cmd.add_argument("file", type=Path, help="JSON list of task definitions")
    cmd.add_argument("--url", default=DEFAULT_URL, help=f"service URL (default {DEFAULT_URL})")
    cmd.add_argument(
        "--prune",
        action="store_true",
        help="delete tasks of the file's pipelines it no longer lists",
    )
    cmd.add_argument("--trigger", action="store_true", help="start a run of every root now")
    cmd.add_argument("--check", action="store_true", help="only validate the file; send nothing")
    args = parser.parse_args(argv)

    try:
        tasks = prepare(load_tasks(args.file))
        if args.check:
            print(f"ok: {len(tasks)} tasks, roots: {', '.join(roots(tasks)) or 'none'}")
            return 0
        with httpx.Client(base_url=args.url, timeout=10) as client:
            for line in apply(client, tasks, prune_stale=args.prune, start=args.trigger):
                print(line)
    except ApplyError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    except httpx.TransportError as exc:
        print(f"error: cannot reach {args.url}: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
