"""Scheduler: decides *what* runs next and *when* — never *how*.

Keys are opaque strings: ``task_id`` for schedule ticks, ``retry:<run_id>`` for retries.
"""

from __future__ import annotations

import asyncio
import heapq
import itertools
import logging
from collections.abc import Callable, Coroutine, Iterable
from dataclasses import dataclass, field
from typing import Any

from taskflow.core.ports import Clock

logger = logging.getLogger(__name__)

DEFAULT_COMPACT_MIN_GARBAGE = 64

OnDue = Callable[[str], Coroutine[Any, Any, None]]
"""Called with the key whose time has come; runs as a separate asyncio task."""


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

    ``run()`` sleeps until the earliest tick (no polling) and hands due keys to
    ``on_due``, each in its own task, so a slow or failing callback never delays the
    next tick.

    Complexity: ``schedule`` O(log n); ``cancel`` amortised O(1); next due tick O(1)
    to peek, amortised O(log n) to pop (each dead entry is popped at most once).
    """

    def __init__(
        self,
        clock: Clock,
        on_due: OnDue,
        *,
        compact_min_garbage: int = DEFAULT_COMPACT_MIN_GARBAGE,
    ) -> None:
        self._clock = clock
        self._on_due = on_due
        self._compact_min_garbage = compact_min_garbage
        self._heap: list[Entry] = []
        self._live: dict[str, Entry] = {}
        self._seq = itertools.count()
        self._cancelled = 0
        self._wakeup = asyncio.Event()
        # The event loop keeps only weak references to tasks: an on_due task nobody
        # references can be garbage-collected mid-flight. Hold them until done.
        self._in_flight: set[asyncio.Task[None]] = set()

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

    @property
    def in_flight(self) -> int:
        """``on_due`` callbacks started and not yet finished."""
        return len(self._in_flight)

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
        # Unconditional: the new tick may be earlier than the one the loop sleeps on.
        self._wakeup.set()

    def schedule_many(self, items: Iterable[tuple[str, float]]) -> None:
        """Schedule many ``(key, run_at)`` at once: append all, then one ``heapify``.

        Startup books the tick of every root together; n pushes cost O(n log n), one
        ``heapify`` of the list O(n). Same semantics as ``schedule`` for each item, in
        order: an existing tick of a key is replaced, and equal times keep FIFO order
        because ``seq`` grows in the order of ``items``.
        """
        for key, run_at in items:
            self.cancel(key)
            entry = Entry(run_at, next(self._seq), key)
            self._heap.append(entry)  # heap order is restored once, below
            self._live[key] = entry
        heapq.heapify(self._heap)
        self._wakeup.set()

    def cancel(self, key: str) -> bool:
        """Cancel the pending tick of ``key``. Returns ``False`` if none. O(1)."""
        entry = self._live.pop(key, None)
        if entry is None:
            return False
        entry.cancelled = True
        self._cancelled += 1
        self._maybe_compact()
        # Not needed for correctness (a dead top is skipped on waking), but keeps the
        # invariant "every heap mutation sets the event", which the loop relies on.
        self._wakeup.set()
        return True

    async def run(self) -> None:
        """Main loop: fire due keys until cancelled."""
        while True:
            # Order is clear -> inspect -> wait. Any schedule()/cancel() that happens
            # after clear() leaves the event set, so the wait below returns at once and
            # we re-inspect. Clearing *after* inspecting (or after waking) could erase
            # a set() for a tick we have not seen, and the loop would oversleep it:
            # the classic lost wake-up.
            self._wakeup.clear()
            self._discard_cancelled_top()
            if not self._heap:
                # Blocks on the event alone: an empty scheduler costs no CPU.
                await self._wakeup.wait()
                continue

            woke_early = await self._clock.sleep_until(self._heap[0].run_at, self._wakeup)
            # is_set() as well: a clock may report a timeout that raced with set()
            # in the same loop iteration. Re-inspecting is always safe.
            if woke_early or self._wakeup.is_set():
                continue
            key = self.pop_due(self._clock.now())
            if key is not None:
                self._dispatch(key)

    def _dispatch(self, key: str) -> None:
        task = asyncio.create_task(self._on_due(key), name=f"on_due:{key}")
        self._in_flight.add(task)
        task.add_done_callback(self._on_task_done)

    def _on_task_done(self, task: asyncio.Task[None]) -> None:
        self._in_flight.discard(task)
        if task.cancelled():
            return
        # Retrieving the exception here both logs it and silences asyncio's
        # "Task exception was never retrieved" at garbage collection.
        exc = task.exception()
        if exc is not None:
            logger.error("on_due failed: %s", task.get_name(), exc_info=exc)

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
