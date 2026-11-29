"""Tests for DAGSchedulerSimulator (PLAN.md 5.9.4)."""

from __future__ import annotations

import pytest

from taskflow.core.dag import Dag, topo_sort
from taskflow.core.forecast.critical_path import critical_path
from taskflow.core.forecast.simulator import SimulationResult, simulate
from taskflow.core.policies import fifo


def _dag(depends_on: dict[str, list[str]]) -> Dag:
    return Dag.from_dependencies(depends_on)


def _sim(
    depends_on: dict[str, list[str]],
    durations: dict[str, float],
    workers: int = 999,
    now: float = 0.0,
    finished_at: dict[str, float] | None = None,
    running_until: dict[str, float] | None = None,
) -> SimulationResult:
    dag = _dag(depends_on)
    return simulate(
        dag.children,
        dag.parents,
        workers,
        finished_at=finished_at or {},
        running_until=running_until or {},
        duration=durations.__getitem__,
        priority=fifo,
        now=now,
    )


def _cpm(
    depends_on: dict[str, list[str]],
    durations: dict[str, float],
    now: float = 0.0,
    finished_at: dict[str, float] | None = None,
    running_until: dict[str, float] | None = None,
) -> float:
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
    ).finish_at


# ---------------------------------------------------------------------------
# Basic properties
# ---------------------------------------------------------------------------


def test_unlimited_workers_matches_cpm() -> None:
    """With workers >= graph width, simulation == CPM (no queueing delays)."""
    deps: dict[str, list[str]] = {"a": [], "b": ["a"], "c": ["a"], "d": ["b", "c"]}
    durations = {"a": 1.0, "b": 5.0, "c": 3.0, "d": 2.0}
    sim = _sim(deps, durations, workers=999)
    cpm = _cpm(deps, durations)
    assert sim.finish_at == pytest.approx(cpm)


def test_one_worker_equals_sum_of_durations() -> None:
    """With a single worker, tasks run one by one: total = sum of durations."""
    deps: dict[str, list[str]] = {"a": [], "b": [], "c": []}
    durations = {"a": 3.0, "b": 5.0, "c": 2.0}
    sim = _sim(deps, durations, workers=1)
    assert sim.finish_at == pytest.approx(sum(durations.values()))


def test_linear_chain_one_worker() -> None:
    """Linear chain is not affected by the worker limit (always sequential)."""
    deps: dict[str, list[str]] = {"a": [], "b": ["a"], "c": ["b"]}
    durations = {"a": 2.0, "b": 3.0, "c": 4.0}
    sim1 = _sim(deps, durations, workers=1)
    sim_inf = _sim(deps, durations, workers=999)
    assert sim1.finish_at == pytest.approx(sim_inf.finish_at)
    assert sim1.finish_at == pytest.approx(9.0)


def test_diamond_one_worker() -> None:
    """Diamond A->B, A->C, B->D, C->D with 1 worker: A, then B or C, then D."""
    deps: dict[str, list[str]] = {"a": [], "b": ["a"], "c": ["a"], "d": ["b", "c"]}
    durations = {"a": 1.0, "b": 2.0, "c": 3.0, "d": 1.0}
    sim = _sim(deps, durations, workers=1)
    # a=1, then b (arrives first, fifo) =2, then c=3, then d=1 → total=7
    assert sim.finish_at == pytest.approx(7.0)


def test_diamond_two_workers() -> None:
    """Diamond with 2 workers: b and c run in parallel."""
    deps: dict[str, list[str]] = {"a": [], "b": ["a"], "c": ["a"], "d": ["b", "c"]}
    durations = {"a": 1.0, "b": 2.0, "c": 3.0, "d": 1.0}
    sim = _sim(deps, durations, workers=2)
    # a=1, b and c in parallel (c finishes at 4), d starts 4, finishes 5
    assert sim.finish_at == pytest.approx(5.0)


def test_simulation_never_earlier_than_cpm() -> None:
    """Simulation finish_at >= CPM finish_at for any worker count."""
    deps: dict[str, list[str]] = {"a": [], "b": [], "c": ["a", "b"], "d": ["c"]}
    durations = {"a": 5.0, "b": 10.0, "c": 3.0, "d": 7.0}
    cpm = _cpm(deps, durations)
    for w in [1, 2, 3, 100]:
        sim = _sim(deps, durations, workers=w)
        assert sim.finish_at >= cpm - 1e-9, f"workers={w}: sim {sim.finish_at} < cpm {cpm}"


def test_work_conserving_invariant() -> None:
    """At the moment simulation assigns a task to a worker, all earlier slots are taken."""
    # We verify this indirectly: the result should not be worse than
    # individually scheduling tasks one by one (FIFO, 2 workers).
    deps: dict[str, list[str]] = {"a": [], "b": [], "c": [], "d": ["a", "b", "c"]}
    durations = {"a": 1.0, "b": 2.0, "c": 3.0, "d": 1.0}
    sim2 = _sim(deps, durations, workers=2)
    sim3 = _sim(deps, durations, workers=3)
    # More workers -> finish at least as early
    assert sim2.finish_at >= sim3.finish_at - 1e-9


def test_already_finished_tasks_are_respected() -> None:
    """Tasks in ``finished_at`` are not re-run."""
    deps: dict[str, list[str]] = {"a": [], "b": ["a"]}
    durations = {"a": 999.0, "b": 5.0}
    # a is already done at t=2
    sim = _sim(deps, durations, workers=1, now=2.0, finished_at={"a": 2.0})
    assert sim.finish_at == pytest.approx(7.0)
    assert "a" not in sim.finish_times or sim.finish_times["a"] == pytest.approx(2.0)
    assert sim.finish_times["b"] == pytest.approx(7.0)


def test_running_tasks_appear_as_events() -> None:
    """Running tasks contribute their estimated completion to the event queue."""
    deps: dict[str, list[str]] = {"a": [], "b": ["a"]}
    durations = {"a": 999.0, "b": 5.0}
    # a is running and will finish at t=4
    sim = _sim(deps, durations, workers=1, now=0.0, running_until={"a": 4.0})
    assert sim.finish_at == pytest.approx(9.0)
    assert sim.finish_times["b"] == pytest.approx(9.0)


def test_priority_ties_go_to_the_task_ready_first_not_to_the_name() -> None:
    # One worker, every key equal. a and c start first (names sorted); a finishes at 1
    # and readies z, c finishes at 2 and readies b. z was ready first, so it runs first
    # although "b" < "z". That is how the dispatcher's ReadyItem breaks ties (seq).
    dag = _dag({"a": [], "c": [], "z": ["a"], "b": ["c"]})

    result = simulate(
        dag.children,
        dag.parents,
        1,
        finished_at={},
        running_until={},
        duration=lambda _: 1.0,
        priority=lambda _task, _seq: 0.0,
        now=0.0,
    )

    assert result.finish_times == {"a": 1.0, "c": 2.0, "z": 3.0, "b": 4.0}


def test_freed_slot_goes_to_a_waiting_task_before_the_children_become_ready() -> None:
    # One worker; p runs first, s waits. When p ends, its child k is preferred over s,
    # but the dispatcher refills the slot before it handles p's outcome, so s (already
    # waiting) gets it and k starts after s. The simulator must replay exactly that.
    dag = _dag({"p": [], "s": [], "k": ["p"]})
    urgency = {"p": 0.0, "k": 1.0, "s": 2.0}

    result = simulate(
        dag.children,
        dag.parents,
        1,
        finished_at={},
        running_until={},
        duration=lambda _: 1.0,
        priority=lambda task, _seq: urgency[task],
        now=0.0,
    )

    assert result.finish_times == {"p": 1.0, "s": 2.0, "k": 3.0}
