"""Properties of the forecast simulator on random DAGs (PLAN.md, stage 6).

From the simulated finish times (and the known durations) the whole schedule is
rebuilt: each task occupies a worker on ``[finish - duration, finish)``. The schedule
is then checked against what any valid list schedule must satisfy, plus the two
bounds that pin it from both sides (CPM below, one worker = the sum above).

Durations are small integers: sums of such floats are exact, so equalities hold
without tolerances and a real off-by-something cannot hide inside one.
"""

from __future__ import annotations

import pytest
from hypothesis import given
from hypothesis import strategies as st

from taskflow.core.dag import Dag, topo_sort
from taskflow.core.forecast.critical_path import bottom_levels, critical_path
from taskflow.core.forecast.simulator import SimulationResult, simulate
from taskflow.core.policies import Lcpf, Priority, fifo
from tests.property.strategies import dags

Durations = dict[str, float]


@st.composite
def dags_with_durations(draw: st.DrawFn) -> tuple[Dag, Durations]:
    dag = draw(dags())
    durations = {v: float(draw(st.integers(1, 20))) for v in sorted(dag.parents)}
    return dag, durations


POLICIES = ["fifo", "lcpf"]
"""Passed by pytest as the *first* argument: hypothesis fills the rightmost ones.
Every property must hold for every policy: none of them depends on the order in
which ready tasks are picked, only on picking one whenever a worker is free."""


def make_policy(name: str, dag: Dag, durations: Durations) -> Priority:
    if name == "fifo":
        return fifo
    order = topo_sort(dag.children)
    return Lcpf(bottom_levels(order, dag.children, durations.__getitem__))


def run(dag: Dag, durations: Durations, workers: int, policy: str = "fifo") -> SimulationResult:
    priority = make_policy(policy, dag, durations)
    return simulate(
        dag.children,
        dag.parents,
        workers,
        finished_at={},
        running_until={},
        duration=durations.__getitem__,
        priority=priority,
        now=0.0,
    )


def cpm(dag: Dag, durations: Durations) -> float:
    order = topo_sort(dag.children)
    return critical_path(order, dag.children, dag.parents, durations.__getitem__, 0.0).finish_at


def schedule_of(result: SimulationResult, durations: Durations) -> dict[str, tuple[float, float]]:
    """task -> (start, finish) of its run in the simulation."""
    return {v: (f - durations[v], f) for v, f in result.finish_times.items()}


workers_st = st.integers(1, 5)


@pytest.mark.parametrize("policy", POLICIES)
@given(dags_with_durations(), workers_st)
def test_every_task_runs_once_after_all_its_parents(
    policy: str, case: tuple[Dag, Durations], workers: int
):
    dag, durations = case

    result = run(dag, durations, workers, policy)

    sched = schedule_of(result, durations)
    assert set(sched) == set(dag.parents)
    for v, (start, _) in sched.items():
        for p in dag.parents[v]:
            assert sched[p][1] <= start, f"{v} started before its parent {p} finished"
    assert result.finish_at == max(f for _, f in sched.values())


@pytest.mark.parametrize("policy", POLICIES)
@given(dags_with_durations(), workers_st)
def test_work_conserving_and_never_over_the_limit(
    policy: str, case: tuple[Dag, Durations], workers: int
):
    """At every event time: at most ``workers`` busy, and if a task is ready but not
    started, all workers are busy. A schedule is piecewise constant between events, so
    checking event times covers every moment."""
    dag, durations = case

    sched = schedule_of(run(dag, durations, workers, policy), durations)

    events = sorted({t for interval in sched.values() for t in interval})
    for t in events:
        busy = sum(1 for start, finish in sched.values() if start <= t < finish)
        waiting = [
            v
            for v, (start, _) in sched.items()
            if start > t and all(sched[p][1] <= t for p in dag.parents[v])
        ]
        assert busy <= workers
        assert not waiting or busy == workers, f"t={t}: {waiting} ready, {busy}/{workers} busy"


@pytest.mark.parametrize("policy", POLICIES)
@given(dags_with_durations(), workers_st)
def test_between_critical_path_and_the_sum(policy: str, case: tuple[Dag, Durations], workers: int):
    dag, durations = case

    finish = run(dag, durations, workers, policy).finish_at

    assert cpm(dag, durations) <= finish <= sum(durations.values())


@pytest.mark.parametrize("policy", POLICIES)
@given(dags_with_durations())
def test_enough_workers_reproduce_the_critical_path(policy: str, case: tuple[Dag, Durations]):
    dag, durations = case

    assert run(dag, durations, len(dag), policy).finish_at == cpm(dag, durations)


@pytest.mark.parametrize("policy", POLICIES)
@given(dags_with_durations())
def test_one_worker_runs_everything_back_to_back(policy: str, case: tuple[Dag, Durations]):
    dag, durations = case

    assert run(dag, durations, 1, policy).finish_at == sum(durations.values())
