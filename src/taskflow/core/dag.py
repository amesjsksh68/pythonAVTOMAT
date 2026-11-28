"""Dependency graph: cycle detection, topological order, reachability.

The graph is stored as two adjacency dicts rather than a matrix: pipelines are sparse
(a task has a handful of dependencies, not V of them), so a matrix would spend O(V²)
memory on zeros, and "who waits for x" would cost O(V) to scan instead of O(deg).

* ``children[x]`` — tasks that wait for ``x`` (the coordinator walks this on success);
* ``parents[x]`` — tasks ``x`` waits for (its in-degree seeds the per-run counters).

Edge direction everywhere: ``dependency -> dependent``.

Every function sorts what it iterates. Python sets have no stable order across runs
(hash randomisation), and an algorithm that reports a different cycle or a different
topological order from run to run is a nightmare to test and to debug.
"""

from __future__ import annotations

from collections import deque
from collections.abc import Collection, Iterable, Mapping
from dataclasses import dataclass
from enum import Enum, auto

from taskflow.core.errors import CycleError

Children = Mapping[str, Collection[str]]
"""Adjacency: node -> nodes that depend on it. A node may be absent as a key when it
has no children; it is still part of the graph if it appears as a value."""


class _Color(Enum):
    WHITE = auto()  # not visited yet (represented by absence from the dict)
    GRAY = auto()  # on the current DFS path
    BLACK = auto()  # fully explored: every path from it is known to be acyclic


def nodes_of(children: Children) -> set[str]:
    """All nodes of the graph: keys and everything they point to. O(V + E)."""
    nodes = set(children)
    for targets in children.values():
        nodes.update(targets)
    return nodes


def find_cycle(children: Children) -> list[str] | None:
    """Return one cycle as a closed path ``[a, b, c, a]``, or ``None`` if acyclic.

    DFS with three colours. An edge into a GRAY node points back to a node on the
    current path — a back edge, and therefore a cycle; the path from that node to
    here *is* the cycle. An edge into a BLACK node is safe: everything below it was
    already explored without finding one. Two colours (visited / not) cannot tell
    these cases apart: in the diamond A->B->D, A->C->D, D is visited a second time
    without any cycle.

    Iterative, with an explicit stack of child iterators: recursion would hit Python's
    limit (~1000 frames) on a chain of 1000 tasks. O(V + E) plus sorting.
    """
    color: dict[str, _Color] = {}
    for start in sorted(nodes_of(children)):
        if start in color:
            continue
        color[start] = _Color.GRAY
        path = [start]
        stack = [iter(sorted(children.get(start, ())))]
        while stack:
            child = next(stack[-1], None)
            if child is None:
                stack.pop()
                color[path.pop()] = _Color.BLACK
                continue
            state = color.get(child)
            if state is _Color.GRAY:
                return [*path[path.index(child) :], child]
            if state is None:
                color[child] = _Color.GRAY
                path.append(child)
                stack.append(iter(sorted(children.get(child, ()))))
    return None


def topo_sort(children: Children) -> list[str]:
    """Order nodes so that every dependency comes before its dependents.

    Kahn's algorithm: repeatedly take a node nobody waits on any more. A ``deque``
    makes taking from the front O(1) (``list.pop(0)`` is O(V)). Start nodes and each
    node's children are taken in sorted order, so the result is deterministic.

    If some nodes never reach in-degree 0 they sit on a cycle, so
    ``len(order) != len(nodes)`` detects it; ``CycleError`` then carries the path
    found by ``find_cycle`` for a useful message. O(V + E) plus sorting.
    """
    nodes = nodes_of(children)
    indegree = dict.fromkeys(nodes, 0)
    for targets in children.values():
        for target in targets:
            indegree[target] += 1

    queue = deque(sorted(n for n in nodes if indegree[n] == 0))
    order: list[str] = []
    while queue:
        node = queue.popleft()
        order.append(node)
        for child in sorted(children.get(node, ())):
            indegree[child] -= 1
            if indegree[child] == 0:
                queue.append(child)

    if len(order) != len(nodes):
        raise CycleError(find_cycle(children) or sorted(nodes - set(order)))
    return order


def reachable(children: Children, root: str) -> set[str]:
    """``root`` and every node reachable from it. BFS, O(V + E) of the reached part."""
    seen = {root}
    queue = deque([root])
    while queue:
        for child in children.get(queue.popleft(), ()):
            if child not in seen:
                seen.add(child)
                queue.append(child)
    return seen


@dataclass(frozen=True, slots=True)
class Dag:
    """Immutable dependency graph with both adjacency directions.

    Immutable on purpose: the registry builds a new ``Dag`` for every change and a
    running pipeline keeps the one it started with, so editing tasks mid-run cannot
    change the graph under it.

    Every node is a key of both dicts (with an empty set when it has no edges), so
    lookups never need ``.get``.
    """

    children: Mapping[str, frozenset[str]]
    parents: Mapping[str, frozenset[str]]

    @classmethod
    def from_dependencies(cls, depends_on: Mapping[str, Iterable[str]]) -> Dag:
        """Build from ``task -> its dependencies`` (the ``depends_on`` lists). O(V + E)."""
        parents = {task: frozenset(deps) for task, deps in depends_on.items()}
        children: dict[str, set[str]] = {task: set() for task in parents}
        for task, deps in list(parents.items()):  # list: the loop adds missing deps
            for dep in deps:
                children.setdefault(dep, set()).add(task)
                parents.setdefault(dep, frozenset())
        return cls(
            children={task: frozenset(kids) for task, kids in children.items()},
            parents=parents,
        )

    def __contains__(self, node: object) -> bool:
        return node in self.parents

    def __len__(self) -> int:
        return len(self.parents)

    def reachable(self, root: str) -> set[str]:
        """``root`` and everything that (transitively) depends on it. O(V + E)."""
        return reachable(self.children, root)

    def descendants(self, node: str) -> set[str]:
        """Everything that (transitively) depends on ``node``, ``node`` excluded."""
        return self.reachable(node) - {node}

    def subgraph(self, nodes: Collection[str]) -> Dag:
        """The graph induced by ``nodes``: edges leaving the set are dropped. O(V + E)."""
        keep = set(nodes)
        return Dag(
            children={n: self.children[n] & keep for n in keep},
            parents={n: self.parents[n] & keep for n in keep},
        )
