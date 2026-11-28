"""The dependency graph as a Mermaid flowchart, optionally coloured by run status.

Node ids are prefixed (``n_fetch``) and the task id goes into the label: Mermaid has
reserved words (a task called ``end`` would close the chart), and the prefix makes
any valid task id a safe node id. Everything is sorted, so the same graph always
renders the same text (stable diffs, cacheable, testable).
"""

from __future__ import annotations

from collections.abc import Mapping

from taskflow.core.dag import Dag
from taskflow.models import RunStatus

STATUS_STYLES: dict[RunStatus, str] = {
    RunStatus.PENDING: "fill:#f1f3f5,stroke:#868e96",
    RunStatus.RUNNING: "fill:#d0ebff,stroke:#1c7ed6,stroke-width:2px",
    RunStatus.RETRYING: "fill:#fff3bf,stroke:#f59f00",
    RunStatus.SUCCESS: "fill:#d3f9d8,stroke:#2f9e44",
    RunStatus.FAILED: "fill:#ffe3e3,stroke:#e03131,stroke-width:2px",
    RunStatus.SKIPPED: "fill:#f8f9fa,stroke:#adb5bd,stroke-dasharray:4 3",
    RunStatus.CANCELLED: "fill:#f8f9fa,stroke:#495057,stroke-dasharray:2 2",
}


def node_id(task_id: str) -> str:
    return f"n_{task_id}"


def to_mermaid(dag: Dag, statuses: Mapping[str, RunStatus] | None = None) -> str:
    """``flowchart LR`` with one node per task and one edge per dependency.

    With ``statuses`` (task -> status of its run), each node gets the class of its
    status; tasks without a run stay unstyled.
    """
    lines = ["flowchart LR"]
    if statuses:
        lines += [f"  classDef {status} {style}" for status, style in STATUS_STYLES.items()]
    lines += [f'  {node_id(task)}["{task}"]' for task in sorted(dag.parents)]
    lines += [
        f"  {node_id(parent)} --> {node_id(child)}"
        for parent in sorted(dag.children)
        for child in sorted(dag.children[parent])
    ]
    for task, status in sorted((statuses or {}).items()):
        if task in dag:
            lines.append(f"  class {node_id(task)} {status}")
    return "\n".join(lines) + "\n"
