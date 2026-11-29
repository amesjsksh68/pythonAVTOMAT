"""Hypothesis strategies shared by the property tests."""

from __future__ import annotations

from hypothesis import strategies as st

from taskflow.core.dag import Dag

MAX_NODES = 12


@st.composite
def dags(draw: st.DrawFn, min_nodes: int = 1, max_nodes: int = MAX_NODES) -> Dag:
    """A random DAG, acyclic by construction.

    Nodes get a hidden rank 0..n-1 and edges only go from a lower rank to a higher one,
    so no cycle is possible and every DAG on n nodes can come out. The names are a
    random permutation of the ranks: if names followed the ranks, an algorithm that
    sorts by name (topo_sort does, for determinism) would get the answer for free.
    Two-digit numbers on purpose: "t10" < "t2" as strings, unlike 10 > 2.
    """
    n = draw(st.integers(min_nodes, max_nodes))
    names = draw(st.permutations([f"t{i}" for i in range(n)]))
    pairs = [(i, j) for i in range(n) for j in range(i + 1, n)]
    edges = draw(st.sets(st.sampled_from(pairs))) if pairs else set()
    depends_on: dict[str, list[str]] = {name: [] for name in names}
    for i, j in edges:
        depends_on[names[j]].append(names[i])
    return Dag.from_dependencies(depends_on)


def edges_of(dag: Dag) -> list[tuple[str, str]]:
    """Every edge ``dependency -> dependent``."""
    return [(u, v) for u, kids in dag.children.items() for v in kids]
