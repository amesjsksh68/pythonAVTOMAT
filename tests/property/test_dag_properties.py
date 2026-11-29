"""Properties of the graph algorithms on random DAGs (PLAN.md, stage 6)."""

from __future__ import annotations

import itertools

import pytest
from hypothesis import given
from hypothesis import strategies as st

from taskflow.core.dag import Dag, find_cycle, topo_sort
from taskflow.core.errors import CycleError
from tests.property.strategies import dags, edges_of


@given(dags())
def test_topo_sort_is_a_permutation_that_respects_every_edge(dag: Dag):
    order = topo_sort(dag.children)

    assert sorted(order) == sorted(dag.parents)  # every node exactly once
    position = {node: i for i, node in enumerate(order)}
    for u, v in edges_of(dag):
        assert position[u] < position[v], f"{u} -> {v} but {v} comes first"


@given(dags())
def test_topo_sort_is_deterministic(dag: Dag):
    # Same graph, keys and children as lists in two opposite orders: lists keep their
    # order (sets would not), so the algorithm really sees different iteration orders.
    ascending = {node: sorted(dag.children[node]) for node in sorted(dag.children)}
    descending = {
        node: sorted(dag.children[node], reverse=True)
        for node in sorted(dag.children, reverse=True)
    }

    assert topo_sort(ascending) == topo_sort(descending) == topo_sort(dag.children)


@given(dags())
def test_no_cycle_is_reported_in_a_dag(dag: Dag):
    assert find_cycle(dag.children) is None


@given(dags(min_nodes=2), st.data())
def test_a_back_edge_creates_a_cycle_that_is_found_and_real(dag: Dag, data: st.DataObject):
    # Pick u before v in a topological order and add v -> u: there is now a cycle if
    # (and only if) v is reachable from u. Make sure it is by also adding u -> v.
    order = topo_sort(dag.children)
    i = data.draw(st.integers(0, len(order) - 2))
    j = data.draw(st.integers(i + 1, len(order) - 1))
    u, v = order[i], order[j]
    children = {node: set(kids) for node, kids in dag.children.items()}
    children[u].add(v)
    children[v].add(u)

    cycle = find_cycle(children)

    assert cycle is not None
    assert cycle[0] == cycle[-1]  # closed path
    assert len(set(cycle)) == len(cycle) - 1  # simple: no node repeats inside
    for a, b in itertools.pairwise(cycle):
        assert b in children[a], f"{a} -> {b} is not an edge"
    with pytest.raises(CycleError):
        topo_sort(children)
