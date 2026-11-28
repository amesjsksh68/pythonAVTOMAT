"""DAG algorithms: cycles with their path, Kahn's order, reachability, the Dag value."""

import itertools

import pytest

from taskflow.core.dag import Dag, find_cycle, nodes_of, reachable, topo_sort
from taskflow.core.errors import CycleError, TaskflowError

DIAMOND = {"a": {"b", "c"}, "b": {"d"}, "c": {"d"}}


def assert_is_cycle(path: list[str], children: dict[str, set[str]]) -> None:
    """A closed walk along real edges, visiting no node twice except the ends."""
    assert path[0] == path[-1]
    assert len(set(path[:-1])) == len(path) - 1
    for src, dst in itertools.pairwise(path):
        assert dst in children.get(src, set()), f"{src} -> {dst} is not an edge"


def test_nodes_include_leaves_that_are_not_keys() -> None:
    assert nodes_of(DIAMOND) == {"a", "b", "c", "d"}


def test_acyclic_graphs_have_no_cycle() -> None:
    assert find_cycle({}) is None
    assert find_cycle({"a": set()}) is None
    # The diamond revisits d from c after d is done: BLACK, not a cycle. A two-colour
    # DFS would report a false cycle here.
    assert find_cycle(DIAMOND) is None


def test_self_loop_is_a_cycle_of_one() -> None:
    assert find_cycle({"a": {"a"}}) == ["a", "a"]


def test_cycle_path_is_exact() -> None:
    assert find_cycle({"a": {"b"}, "b": {"c"}, "c": {"a"}}) == ["a", "b", "c", "a"]


def test_cycle_path_excludes_the_tail_leading_into_it() -> None:
    # start -> x -> y -> z -> x: "start" leads into the cycle but is not on it.
    children = {"start": {"x"}, "x": {"y"}, "y": {"z"}, "z": {"x"}}

    path = find_cycle(children)

    assert path == ["x", "y", "z", "x"]


def test_cycle_found_behind_an_acyclic_part() -> None:
    children = {"a": {"b", "c"}, "b": {"d"}, "c": {"d"}, "d": {"e"}, "e": {"f"}, "f": {"d"}}

    path = find_cycle(children)

    assert path is not None
    assert_is_cycle(path, children)
    assert set(path) == {"d", "e", "f"}


def test_long_chain_does_not_hit_the_recursion_limit() -> None:
    n = 5_000
    chain = {f"t{i}": {f"t{i + 1}"} for i in range(n)}
    assert find_cycle(chain) is None

    chain[f"t{n}"] = {"t0"}
    path = find_cycle(chain)
    assert path is not None
    assert len(path) == n + 2


def test_topo_sort_puts_dependencies_first() -> None:
    order = topo_sort(DIAMOND)

    assert order == ["a", "b", "c", "d"]


def test_topo_sort_is_deterministic_and_sorted_among_equals() -> None:
    children = {"z": set(), "m": {"x"}, "a": {"x"}}

    assert topo_sort(children) == ["a", "m", "z", "x"]


def test_topo_sort_respects_every_edge_on_a_wider_graph() -> None:
    children = {
        "fetch": {"stats", "report"},
        "stats": {"summary"},
        "report": {"summary"},
        "summary": set(),
        "other": {"report"},
    }

    order = topo_sort(children)
    position = {node: i for i, node in enumerate(order)}

    assert sorted(order) == sorted(nodes_of(children))
    for src, targets in children.items():
        for dst in targets:
            assert position[src] < position[dst]


def test_topo_sort_raises_cycle_error_with_path() -> None:
    with pytest.raises(CycleError) as info:
        topo_sort({"a": {"b"}, "b": {"c"}, "c": {"b"}})

    assert info.value.path == ["b", "c", "b"]
    assert isinstance(info.value, TaskflowError)
    assert info.value.code == "cycle"
    assert info.value.details() == {"path": ["b", "c", "b"]}
    assert "b -> c -> b" in str(info.value)


def test_reachable_includes_root_and_stops_at_leaves() -> None:
    assert reachable(DIAMOND, "a") == {"a", "b", "c", "d"}
    assert reachable(DIAMOND, "b") == {"b", "d"}
    assert reachable(DIAMOND, "d") == {"d"}
    assert reachable(DIAMOND, "unknown") == {"unknown"}


def test_dag_from_dependencies_builds_both_directions() -> None:
    dag = Dag.from_dependencies({"a": [], "b": ["a"], "c": ["a"], "d": ["b", "c"]})

    assert dag.children == {
        "a": frozenset({"b", "c"}),
        "b": frozenset({"d"}),
        "c": frozenset({"d"}),
        "d": frozenset(),
    }
    assert dag.parents == {
        "a": frozenset(),
        "b": frozenset({"a"}),
        "c": frozenset({"a"}),
        "d": frozenset({"b", "c"}),
    }
    assert len(dag) == 4
    assert "d" in dag
    assert "x" not in dag


def test_dag_registers_dependencies_missing_as_keys() -> None:
    dag = Dag.from_dependencies({"b": ["a"]})

    assert dag.parents["a"] == frozenset()
    assert dag.children["a"] == frozenset({"b"})


def test_dag_descendants_exclude_the_node() -> None:
    dag = Dag.from_dependencies({"a": [], "b": ["a"], "c": ["a"], "d": ["b", "c"]})

    assert dag.descendants("a") == {"b", "c", "d"}
    assert dag.descendants("b") == {"d"}
    assert dag.descendants("d") == set()
    assert dag.reachable("c") == {"c", "d"}


def test_subgraph_drops_edges_leaving_the_set() -> None:
    dag = Dag.from_dependencies({"a": [], "b": ["a"], "x": [], "y": ["x", "b"]})

    sub = dag.subgraph({"a", "b"})

    assert sub.children == {"a": frozenset({"b"}), "b": frozenset()}
    assert sub.parents == {"a": frozenset(), "b": frozenset({"a"})}
