"""Coordinator: pipeline runs and the dispatcher of ready tasks."""

from __future__ import annotations

import heapq
import itertools
from dataclasses import dataclass, field

from taskflow.core.policies import Priority, fifo


@dataclass(order=True, slots=True)
class ReadyItem:
    """A task whose dependencies are done, waiting for a worker slot.

    Ordered by ``(priority, seq)`` only: ``seq`` is unique, so ties on the policy key
    fall back to readiness order and the id fields are never compared.
    """

    priority: float
    seq: int
    pipeline_run_id: int = field(compare=False)
    task_id: str = field(compare=False)


class ReadyQueue:
    """One global min-heap of ready tasks across all pipeline runs.

    Global, not one heap per run: the worker slots are shared, so "who runs next" is a
    single decision over every run. Per-run heaps would need a second policy to pick
    the run, which is exactly what ``priority`` already decides.

    Entries are never removed from the middle. When a run is cancelled its entries go
    stale and the dispatcher skips them on pop (lazy deletion, as in the Scheduler).

    Complexity: ``push`` / ``pop`` O(log n), ``peek`` O(1).
    """

    def __init__(self, priority: Priority = fifo) -> None:
        self._priority = priority
        self._heap: list[ReadyItem] = []
        self._seq = itertools.count()

    def __len__(self) -> int:
        return len(self._heap)

    def push(self, pipeline_run_id: int, task_id: str) -> ReadyItem:
        seq = next(self._seq)
        item = ReadyItem(self._priority(task_id, seq), seq, pipeline_run_id, task_id)
        heapq.heappush(self._heap, item)
        return item

    def pop(self) -> ReadyItem:
        """Remove and return the item with the smallest key; ``IndexError`` if empty."""
        return heapq.heappop(self._heap)
