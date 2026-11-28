"""Scheduler: decides *what* runs next and *when* — never *how*.

Keys are opaque strings: ``task_id`` for schedule ticks, ``retry:<run_id>`` for retries.
"""

from __future__ import annotations

import heapq
import itertools
from dataclasses import dataclass, field

DEFAULT_COMPACT_MIN_GARBAGE = 64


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

    Cancellation is lazy: removing an arbitrary element from a binary heap costs O(n)
    (find it, then restore the heap property), so ``cancel`` only flags the entry and
    drops it from ``_live``; the dead entry is discarded when it surfaces at the top.

    Dead entries far in the future may never surface (think of a key rescheduled
    every second), so the heap is *compacted* — rebuilt from live entries with an
    O(n) ``heapify`` — once garbage exceeds both ``compact_min_garbage`` and half of
    the heap. The half-heap condition makes the rebuild amortised O(1) per cancel:
    at least n/2 cancels are needed to pay for each O(n) rebuild. The absolute floor
    avoids pointless rebuilds of tiny heaps.

    Complexity: ``schedule`` O(log n); ``cancel`` amortised O(1); next due tick O(1)
    to peek, amortised O(log n) to pop (each dead entry is popped at most once).
    """

    def __init__(self, *, compact_min_garbage: int = DEFAULT_COMPACT_MIN_GARBAGE) -> None:
        self._compact_min_garbage = compact_min_garbage
        self._heap: list[Entry] = []
        self._live: dict[str, Entry] = {}
        self._seq = itertools.count()
        self._cancelled = 0

    def __len__(self) -> int:
        """Number of live (scheduled, not yet fired) keys."""
        return len(self._live)

    def __contains__(self, key: object) -> bool:
        return key in self._live

    @property
    def heap_size(self) -> int:
        """Physical heap size, dead entries included (diagnostics and benchmarks)."""
        return len(self._heap)

    @property
    def cancelled_count(self) -> int:
        """Dead entries still sitting in the heap."""
        return self._cancelled

    def next_run_at(self, key: str) -> float | None:
        """When ``key`` is due, or ``None`` if it is not scheduled. O(1)."""
        entry = self._live.get(key)
        return entry.run_at if entry is not None else None

    def schedule(self, key: str, run_at: float) -> None:
        """Schedule ``key`` at ``run_at``, replacing its existing tick if any. O(log n).

        Replacing is cancel + push rather than editing the entry in place: changing
        ``run_at`` of an element inside the heap would silently break heap order.
        """
        self.cancel(key)
        entry = Entry(run_at, next(self._seq), key)
        heapq.heappush(self._heap, entry)
        self._live[key] = entry

    def cancel(self, key: str) -> bool:
        """Cancel the pending tick of ``key``. Returns ``False`` if none. O(1)."""
        entry = self._live.pop(key, None)
        if entry is None:
            return False
        entry.cancelled = True
        self._cancelled += 1
        self._maybe_compact()
        return True

    def pop_due(self, now: float) -> str | None:
        """Remove and return the earliest live key due at ``now``, or ``None``."""
        self._discard_cancelled_top()
        if not self._heap or self._heap[0].run_at > now:
            return None
        entry = heapq.heappop(self._heap)
        del self._live[entry.key]
        return entry.key

    def _maybe_compact(self) -> None:
        if self._cancelled > self._compact_min_garbage and self._cancelled * 2 > len(self._heap):
            # A filtered list is no longer a valid heap in general, hence heapify.
            # Building in O(n) beats n pushes at O(n log n).
            self._heap = [e for e in self._heap if not e.cancelled]
            heapq.heapify(self._heap)
            self._cancelled = 0

    def _discard_cancelled_top(self) -> None:
        """Pop dead entries off the top so that ``_heap[0]``, if any, is live."""
        while self._heap and self._heap[0].cancelled:
            heapq.heappop(self._heap)
            self._cancelled -= 1
