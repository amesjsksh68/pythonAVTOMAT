"""Task registry: definitions plus the dependency graph, changed transactionally.

Every change (add, replace, remove) is applied to a *copy* of the definitions, the copy
is validated as a whole, and only then does it replace the current state — three plain
attribute assignments with no ``await`` in between, so nobody can observe a half-applied
change. A rejected registration leaves the registry exactly as it was.

The alternative — mutate in place and undo on error — needs an inverse for every kind
of change and breaks the moment an undo is forgotten. Copying is O(V + E) per change,
which is nothing for registration (a human-speed operation on a graph of tens of tasks).

Validation order, from the most to the least specific message:

1. every ``depends_on`` names a registered task;
2. no cycles (``CycleError`` with the path);
3. the pipeline rule: a task with a schedule is a *root* and has no dependencies; every
   other task is reachable from exactly one root. That makes "the pipeline of a root"
   well defined: its tasks, its deadline and its runs never overlap with another one.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import dataclass

from taskflow.core.dag import Dag, find_cycle
from taskflow.core.errors import (
    CycleError,
    NotARoot,
    PipelineRuleViolation,
    TaskAlreadyExists,
    TaskHasDependents,
    TaskNotFound,
    UnknownDependency,
)
from taskflow.models import TaskDefinition


@dataclass(frozen=True, slots=True)
class PipelineSpec:
    """Snapshot of one pipeline taken when a run starts.

    A run keeps its snapshot to the end: editing or deleting tasks meanwhile affects
    the next run, never the current one. Holding references is enough — definitions
    are frozen and the registry replaces its dicts instead of mutating them.
    """

    root: str
    tasks: Mapping[str, TaskDefinition]
    dag: Dag


@dataclass(frozen=True, slots=True)
class RegistrySnapshot:
    """The whole state of a registry at one moment; see ``TaskRegistry.snapshot``."""

    tasks: Mapping[str, TaskDefinition]
    dag: Dag
    root_of: Mapping[str, str]


class TaskRegistry:
    """Task definitions and their graph. Reads O(1); every change O(V + E)."""

    def __init__(self) -> None:
        self._tasks: dict[str, TaskDefinition] = {}
        self._dag = Dag.from_dependencies({})
        self._root_of: dict[str, str] = {}

    def __len__(self) -> int:
        return len(self._tasks)

    def __contains__(self, task_id: object) -> bool:
        return task_id in self._tasks

    @property
    def dag(self) -> Dag:
        return self._dag

    def find(self, task_id: str) -> TaskDefinition | None:
        return self._tasks.get(task_id)

    def get(self, task_id: str) -> TaskDefinition:
        """The definition of ``task_id``; ``TaskNotFound`` if there is none."""
        task = self._tasks.get(task_id)
        if task is None:
            raise TaskNotFound(task_id)
        return task

    def all(self) -> list[TaskDefinition]:
        """All definitions, sorted by id."""
        return [self._tasks[task_id] for task_id in sorted(self._tasks)]

    def root_of(self, task_id: str) -> str:
        """The root of the pipeline ``task_id`` belongs to (itself for a root)."""
        self.get(task_id)
        return self._root_of[task_id]

    def snapshot(self) -> RegistrySnapshot:
        """The current state, O(1): changes replace the dicts instead of mutating them,
        so holding the references is a complete, immutable copy."""
        return RegistrySnapshot(self._tasks, self._dag, self._root_of)

    def restore(self, snapshot: RegistrySnapshot) -> None:
        """Go back to ``snapshot`` (undo a change that could not be persisted)."""
        self._tasks = dict(snapshot.tasks)
        self._dag = snapshot.dag
        self._root_of = dict(snapshot.root_of)

    def pipeline(self, root: str) -> PipelineSpec:
        """Snapshot of the pipeline started by ``root``.

        ``NotARoot`` if ``root`` is a dependent task. The subgraph is closed in both
        directions: by the pipeline rule a parent of a pipeline task is reachable from
        the same root, so no edge leaves the set.
        """
        actual_root = self.root_of(root)
        if actual_root != root:
            raise NotARoot(root, actual_root)
        nodes = self._dag.reachable(root)
        return PipelineSpec(
            root=root,
            tasks={task_id: self._tasks[task_id] for task_id in nodes},
            dag=self._dag.subgraph(nodes),
        )

    def add(self, task: TaskDefinition) -> None:
        """Register a new task; ``TaskAlreadyExists`` if the id is taken."""
        if task.id in self._tasks:
            raise TaskAlreadyExists(task.id)
        self._commit({**self._tasks, task.id: task})

    def replace(self, task: TaskDefinition) -> None:
        """Replace the definition with the same id; ``TaskNotFound`` if there is none."""
        self.get(task.id)
        self._commit({**self._tasks, task.id: task})

    def load(self, tasks: Iterable[TaskDefinition]) -> None:
        """Replace everything with ``tasks`` (startup), validated as one change.

        One commit rather than ``add`` per task: stored definitions come in id order,
        and adding a task before its dependencies would be refused.
        """
        self._commit({task.id: task for task in tasks})

    def remove(self, task_id: str) -> None:
        """Delete a task nobody depends on; ``TaskHasDependents`` otherwise."""
        self.get(task_id)
        dependents = self._dag.children[task_id]
        if dependents:
            raise TaskHasDependents(task_id, sorted(dependents))
        self._commit({k: v for k, v in self._tasks.items() if k != task_id})

    def _commit(self, tasks: dict[str, TaskDefinition]) -> None:
        dag, root_of = _validate(tasks)
        # Only reached if validation passed. No await, so the swap is atomic for
        # every other coroutine.
        self._tasks, self._dag, self._root_of = tasks, dag, root_of


def _validate(tasks: Mapping[str, TaskDefinition]) -> tuple[Dag, dict[str, str]]:
    """Check a candidate set of definitions; return its graph and ``task -> root``."""
    for task_id in sorted(tasks):
        missing = sorted({d for d in tasks[task_id].depends_on if d not in tasks})
        if missing:
            raise UnknownDependency(task_id, missing)

    dag = Dag.from_dependencies({t.id: t.depends_on for t in tasks.values()})
    cycle = find_cycle(dag.children)
    if cycle is not None:
        raise CycleError(cycle)

    return dag, _assign_roots(tasks, dag)


def _assign_roots(tasks: Mapping[str, TaskDefinition], dag: Dag) -> dict[str, str]:
    """Map every task to its single root, or raise ``PipelineRuleViolation``.

    One BFS per root. While the rule holds the BFS regions are disjoint, so the total
    is O(V + E); the first overlap stops the walk with an error.
    """
    roots = sorted(t.id for t in tasks.values() if t.schedule is not None)
    root_of: dict[str, str] = {}
    for root in roots:
        if tasks[root].depends_on:
            raise PipelineRuleViolation(
                root, "a task with a schedule is a pipeline root and cannot have dependencies"
            )
        for task_id in sorted(dag.reachable(root)):
            other = root_of.get(task_id)
            if other is not None:
                raise PipelineRuleViolation(
                    task_id, f"reachable from two pipeline roots: {other!r} and {root!r}"
                )
            root_of[task_id] = root

    for task_id in sorted(tasks):
        if task_id not in root_of:
            raise PipelineRuleViolation(
                task_id,
                "not reachable from any scheduled task: give it a schedule "
                "or make it depend on a task of a pipeline",
            )
    return root_of
