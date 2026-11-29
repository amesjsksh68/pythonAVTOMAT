"""Smoke tests for benchmarks/policies.py."""

from __future__ import annotations

import random
from pathlib import Path

import pytest
from benchmarks.policies import (
    POLICIES,
    SHAPES,
    chains_dag,
    lower_bound,
    make_policy,
    makespan,
    plot,
    run_cell,
)

from taskflow.core.dag import topo_sort


@pytest.mark.parametrize("shape", list(SHAPES))
def test_generated_dags_are_acyclic_with_positive_durations(shape: str):
    dag, durations = SHAPES[shape](random.Random(3))

    assert len(topo_sort(dag.children)) == len(dag)
    assert set(durations) == set(dag.parents)
    assert all(d > 0 for d in durations.values())


@pytest.mark.parametrize("policy", POLICIES)
def test_no_policy_beats_the_lower_bound(policy: str):
    rng = random.Random(5)
    for _ in range(20):
        dag, durations = chains_dag(rng)
        span = makespan(dag, durations, 3, make_policy(policy, dag, durations, rng))
        assert span >= lower_bound(dag, durations, 3) * (1 - 1e-12)


def test_cell_reports_ratios_and_shares(tmp_path: Path):
    cells = [run_cell(shape, w, n_dags=5) for shape in SHAPES for w in (2, 4, 8)]

    for cell in cells:
        assert set(cell.ratio) == set(POLICIES)
        assert all(r >= 1 - 1e-12 for r in cell.ratio.values())
        assert 0 <= cell.lcpf_wins + cell.lcpf_losses <= 1
    assert plot(cells, tmp_path).read_bytes()[1:4] == b"PNG"
