"""Critical-path analysis and bottom-levels for a DAG (PLAN.md 5.9.3).

critical_path: EF-DP in topological order. O(V + E).
bottom_levels: used by the lcpf priority policy (stage 6).

Finding the longest path in a general graph is NP-hard; in a DAG it is
O(V + E) because the topological order means every node's latest-finishing
parent is known by the time we process the node.
"""

from __future__ import annotations

from collections.abc import Callable, Collection, Mapping
from dataclasses import dataclass, field


@dataclass(frozen=True)
class CriticalPathResult:
    finish_at: float
    path: list[str] = field(default_factory=list)


def critical_path(
    topo_order: list[str],
    children: Mapping[str, Collection[str]],
    parents: Mapping[str, Collection[str]],
    duration: Callable[[str], float],
    now: float,
    *,
    finished_at: Mapping[str, float] | None = None,
    running_until: Mapping[str, float] | None = None,
) -> CriticalPathResult:
    """Earliest-finish DP — a lower bound on the pipeline finish time.

    Three cases per task (PLAN.md 5.9.3):
    - finished_at[v] is known: EF = finished_at[v] (actual, not estimated).
    - running_until[v] is known: EF = running_until[v] (estimated remaining).
    - otherwise (pending): EF = max(EF of parents, now) + duration(v).

    ``running_until`` and ``finished_at`` carry wall-clock times; ``now``
    is also wall-clock.  ``duration`` returns seconds.

    Lower bound because the worker-slot limit is ignored; use the
    DAGSchedulerSimulator when you need the constrained estimate.
    """
    _finished = finished_at or {}
    _running = running_until or {}
    ef: dict[str, float] = {}
    pred: dict[str, str | None] = {}  # task -> its critical parent

    for v in topo_order:
        if v in _finished:
            ef[v] = _finished[v]
            pred[v] = None
        elif v in _running:
            ef[v] = _running[v]
            pred[v] = None
        else:
            parent_ef = max((ef[p] for p in parents[v] if p in ef), default=now)
            start = max(parent_ef, now)
            ef[v] = start + duration(v)
            # The parent whose EF is latest determines this task's start.
            best_p: str | None = None
            best_ef = now
            for p in parents[v]:
                if p in ef and ef[p] > best_ef:
                    best_ef = ef[p]
                    best_p = p
            pred[v] = best_p

    if not ef:
        return CriticalPathResult(finish_at=now)
    bottleneck = max(ef, key=lambda v: ef[v])
    return CriticalPathResult(finish_at=ef[bottleneck], path=_reconstruct(pred, bottleneck))


def bottom_levels(
    topo_order: list[str],
    children: Mapping[str, Collection[str]],
    duration: Callable[[str], float],
) -> dict[str, float]:
    """Longest path from each task to any leaf, including the task itself. O(V + E).

    Used by the lcpf (Longest-Critical-Path-First) policy (stage 6): a task with
    a larger bottom level sits on a longer remaining critical path and should run
    before tasks with a shorter one to minimise makespan.
    """
    bl: dict[str, float] = {}
    for v in reversed(topo_order):
        child_max = max((bl.get(c, 0.0) for c in children[v]), default=0.0)
        bl[v] = duration(v) + child_max
    return bl


# ---------------------------------------------------------------------------


def _reconstruct(pred: dict[str, str | None], bottleneck: str) -> list[str]:
    """Trace back through ``pred`` from ``bottleneck`` to build the critical path."""
    path: list[str] = []
    cur: str | None = bottleneck
    seen: set[str] = set()
    while cur is not None and cur not in seen:
        path.append(cur)
        seen.add(cur)
        cur = pred.get(cur)
    path.reverse()
    return path
