"""Scheduler: decides *what* runs next and *when* — never *how*.

Keys are opaque strings: ``task_id`` for schedule ticks, ``retry:<run_id>`` for retries.
"""

from __future__ import annotations

import heapq
import itertools
from dataclasses import dataclass, field


@dataclass(order=True, slots=True)
class Entry:
    """One scheduled tick in the heap.

    Ordered by ``(run_at, seq)`` only. ``seq`` breaks ties FIFO and also guarantees
    that ``key`` is never compared, so ordering does not depend on key names.
    """

    run_at: float
    seq: int
    key: str = field(compare=False)
    cancelled: bool = field(default=False, compare=False)


class Scheduler:
    """Min-heap of ticks with at most one live tick per key.

    Complexity: ``schedule`` O(log n); next due tick O(1) to peek, O(log n) to pop.
    """

    def __init__(self) -> None:
        self._heap: list[Entry] = []
        self._live: dict[str, Entry] = {}
        self._seq = itertools.count()

    def __len__(self) -> int:
        """Number of live (scheduled, not yet fired) keys."""
        return len(self._live)

    def __contains__(self, key: object) -> bool:
        return key in self._live

    def next_run_at(self, key: str) -> float | None:
        """When ``key`` is due, or ``None`` if it is not scheduled. O(1)."""
        entry = self._live.get(key)
        return entry.run_at if entry is not None else None

    def schedule(self, key: str, run_at: float) -> None:
        """Schedule ``key`` at ``run_at``. O(log n)."""
        if key in self._live:
            raise ValueError(f"key {key!r} is already scheduled")
        entry = Entry(run_at, next(self._seq), key)
        heapq.heappush(self._heap, entry)
        self._live[key] = entry

    def pop_due(self, now: float) -> str | None:
        """Remove and return the earliest key due at ``now``, or ``None``. O(log n)."""
        if not self._heap or self._heap[0].run_at > now:
            return None
        entry = heapq.heappop(self._heap)
        del self._live[entry.key]
        return entry.key
