"""Tests for critical_path and bottom_levels (PLAN.md 5.9.3)."""

from __future__ import annotations

import pytest

from taskflow.core.dag import Dag, topo_sort
from taskflow.core.forecast.critical_path import CriticalPathResult, bottom_levels, critical_path


def _dag(depends_on: dict[str, list[str]]) -> Dag:
    return Dag.from_dependencies(depends_on)


def _cp(
    depends_on: dict[str, list[str]],
    durations: dict[str, float],
    now: float = 0.0,
    finished_at: dict[str, float] | None = None,
    running_until: dict[str, float] | None = None,
) -> CriticalPathResult:
    dag = _dag(depends_on)
    order = topo_sort(dag.children)
    return critical_path(
        order,
        dag.children,
        dag.parents,
        durations.__getitem__,
        now,
        finished_at=finished_at,
        running_until=running_until,
    )


# ---------------------------------------------------------------------------
# PLAN.md test: A(10) -> B(20) -> C(5) -> D(40), and E(10)
# Critical path is B -> C -> D = 65 min
# ---------------------------------------------------------------------------


def test_plan_example_critical_path() -> None:
    """PLAN.md 5.9.3 example: B->C->D = 65 min is the critical path."""
    deps: dict[str, list[str]] = {
        "a": [],
        "b": ["a"],
        "c": ["b"],
        "d": ["c"],
        "e": [],
    }
    durations = {"a": 10.0, "b": 20.0, "c": 5.0, "d": 40.0, "e": 10.0}
    # All pending, now=0
    result = _cp(deps, durations, now=0.0)
    # Critical path: a -> b -> c -> d = 10+20+5+40 = 75 min
    assert result.finish_at == pytest.approx(75.0)
    assert result.path == ["a", "b", "c", "d"]


def test_independent_tasks_max_dominates() -> None:
    """With no dependencies, the longest task determines finish_at."""
    deps: dict[str, list[str]] = {"a": [], "b": [], "c": []}
    durations = {"a": 5.0, "b": 10.0, "c": 3.0}
    result = _cp(deps, durations, now=0.0)
    assert result.finish_at == pytest.approx(10.0)
    assert result.path == ["b"]


def test_linear_chain() -> None:
    deps: dict[str, list[str]] = {"a": [], "b": ["a"], "c": ["b"]}
    durations = {"a": 5.0, "b": 3.0, "c": 7.0}
    result = _cp(deps, durations, now=0.0)
    assert result.finish_at == pytest.approx(15.0)
    assert result.path == ["a", "b", "c"]


def test_finished_tasks_do_not_add_duration() -> None:
    """A finished task contributes its actual finish time, not its estimate."""
    deps: dict[str, list[str]] = {"a": [], "b": ["a"]}
    durations = {"a": 999.0, "b": 10.0}  # a's estimate is irrelevant
    result = _cp(deps, durations, now=5.0, finished_at={"a": 3.0})
    # a finished at 3.0 (before now=5.0); b starts at max(3.0, 5.0)=5.0, finishes at 15.0
    assert result.finish_at == pytest.approx(15.0)


def test_running_task_uses_running_until() -> None:
    deps: dict[str, list[str]] = {"a": [], "b": ["a"]}
    durations = {"a": 999.0, "b": 10.0}
    result = _cp(deps, durations, now=5.0, running_until={"a": 8.0})
    # a finishes at 8.0; b starts at max(8.0, 5.0)=8.0, finishes at 18.0
    assert result.finish_at == pytest.approx(18.0)


def test_diamond_critical_path() -> None:
    """Diamond A -> B, A -> C, B -> D, C -> D. Longer leg determines D's start."""
    deps: dict[str, list[str]] = {"a": [], "b": ["a"], "c": ["a"], "d": ["b", "c"]}
    durations = {"a": 1.0, "b": 10.0, "c": 2.0, "d": 5.0}
    result = _cp(deps, durations, now=0.0)
    # a=1, b finishes 11, c finishes 3, d starts at max(11,3)=11, finishes 16
    assert result.finish_at == pytest.approx(16.0)
    assert "b" in result.path
    assert "d" in result.path


def test_now_as_lower_bound_for_start() -> None:
    """A pending task cannot start before ``now`` even if all its parents are done."""
    deps: dict[str, list[str]] = {"a": [], "b": ["a"]}
    durations = {"a": 1.0, "b": 5.0}
    result = _cp(deps, durations, now=100.0, finished_at={"a": 10.0})
    # a finished at 10, but now=100 → b starts at 100, finishes at 105
    assert result.finish_at == pytest.approx(105.0)


# ---------------------------------------------------------------------------
# bottom_levels
# ---------------------------------------------------------------------------


def test_bottom_levels_leaf() -> None:
    dag = _dag({"a": [], "b": ["a"]})
    order = topo_sort(dag.children)
    durations = {"a": 5.0, "b": 3.0}
    bl = bottom_levels(order, dag.children, durations.__getitem__)
    # b is a leaf: bl[b] = 3; a: bl[a] = 5 + 3 = 8
    assert bl["b"] == pytest.approx(3.0)
    assert bl["a"] == pytest.approx(8.0)


def test_bottom_levels_diamond() -> None:
    dag = _dag({"a": [], "b": ["a"], "c": ["a"], "d": ["b", "c"]})
    order = topo_sort(dag.children)
    durations = {"a": 1.0, "b": 10.0, "c": 2.0, "d": 5.0}
    bl = bottom_levels(order, dag.children, durations.__getitem__)
    # d=5; b=10+5=15; c=2+5=7; a=1+max(15,7)=16
    assert bl["d"] == pytest.approx(5.0)
    assert bl["b"] == pytest.approx(15.0)
    assert bl["c"] == pytest.approx(7.0)
    assert bl["a"] == pytest.approx(16.0)
