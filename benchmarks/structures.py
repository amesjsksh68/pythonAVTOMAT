"""Data-structure benchmark for the scheduler's timer queue (PLAN.md, stage 6).

Why a heap: the scheduler answers one question over and over, "which tick is due
first?", while ticks keep arriving. Three ways to answer it:

- ``heap``    — ``heapq``: push O(log n), pop-min O(log n). What ``Scheduler`` uses.
- ``sorted``  — a list kept sorted with ``bisect.insort``: finding the place is
  O(log n), but inserting shifts the tail of the array, O(n) (a fast ``memmove``,
  yet still linear). Stored in descending order, so pop-min is ``list.pop()``, O(1).
- ``polling`` — an unsorted list scanned on every check: push O(1), but every check
  for "what is due" walks all n entries, O(n), whether anything is due or not. This is
  the ``while True: sleep(1)`` design PLAN.md forbids.

Workload ("steady state"): the queue is prefilled with n random times, then each
operation is one push of a random time plus one pop-min, so the size stays n. That is
the scheduler's life: a tick fires, the next one of the same key is booked. The time
per operation as a function of n shows the asymptotics directly.

Usage::

    uv run python -m benchmarks.structures            # 10^3 .. 10^6, tables only
    uv run python -m benchmarks.structures --quick    # 10^3 .. 10^4, a few seconds
"""

from __future__ import annotations

import argparse
import bisect
import heapq
import random
import sys
import time
from abc import ABC, abstractmethod
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import ClassVar

# Allow ``python -m benchmarks.structures`` from the repo root.
sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

FULL_SIZES = (1_000, 10_000, 100_000, 1_000_000)
QUICK_SIZES = (1_000, 10_000)
MIN_BATCH_SEC = 0.2
"""A measurement counts only once one batch of operations takes at least this long."""
FIRST_BATCH = 16
MAX_BATCH = 1 << 20


class TimerQueue(ABC):
    """The two operations the scheduler needs; each structure implements them."""

    name: ClassVar[str]

    @abstractmethod
    def __init__(self, times: list[float]) -> None: ...

    @abstractmethod
    def push(self, t: float) -> None: ...

    @abstractmethod
    def pop_min(self) -> float: ...


class HeapQueue(TimerQueue):
    name = "heap"

    def __init__(self, times: list[float]) -> None:
        self._heap = list(times)
        heapq.heapify(self._heap)  # O(n), not n pushes at O(n log n)

    def push(self, t: float) -> None:
        heapq.heappush(self._heap, t)

    def pop_min(self) -> float:
        return heapq.heappop(self._heap)


class SortedListQueue(TimerQueue):
    name = "sorted"

    def __init__(self, times: list[float]) -> None:
        # Negated, so the list is ascending for bisect while the smallest time sits at
        # the end, where removal costs O(1) instead of the O(n) of pop(0).
        self._items = sorted(-t for t in times)

    def push(self, t: float) -> None:
        bisect.insort(self._items, -t)

    def pop_min(self) -> float:
        return -self._items.pop()


class PollingQueue(TimerQueue):
    name = "polling"

    def __init__(self, times: list[float]) -> None:
        self._items = list(times)

    def push(self, t: float) -> None:
        self._items.append(t)

    def pop_min(self) -> float:
        # One "poll": scan everything for the earliest entry, then remove it by swapping
        # with the last element (O(1); order does not matter in an unsorted list).
        # min + index are two C-level passes: the fastest O(n) scan Python offers, so
        # polling is measured at its best, not handicapped by a Python-level loop.
        items = self._items
        i = items.index(min(items))
        items[i], items[-1] = items[-1], items[i]
        return items.pop()


QUEUES: tuple[type[TimerQueue], ...] = (HeapQueue, SortedListQueue, PollingQueue)


@dataclass(frozen=True)
class QueueResult:
    structure: str
    n: int
    ops: int
    us_per_op: float


def bench_queue(
    cls: type[TimerQueue], n: int, *, min_time: float = MIN_BATCH_SEC, seed: int = 0
) -> QueueResult:
    """Prefill ``cls`` with n random times, then time push + pop-min pairs.

    Batches grow 4x until one takes ``min_time``; only that last batch is reported.
    A fixed operation count fails both ways: right after ``heapify`` a 10^6 heap sits in
    cold memory and its first few dozen operations cost 20x the steady state, while a
    count large enough for the heap would make polling run for minutes. The smaller
    batches before the reported one double as the warm-up.
    """
    rng = random.Random(seed)
    queue = cls([rng.random() for _ in range(n)])
    batch = FIRST_BATCH
    while True:
        # Generated up front: the random number generator must not be part of the timing.
        pushes = [rng.random() for _ in range(batch)]
        start = time.perf_counter()
        for t in pushes:
            queue.push(t)
            queue.pop_min()
        elapsed = time.perf_counter() - start
        if elapsed >= min_time or batch >= MAX_BATCH:
            return QueueResult(cls.name, n, batch, elapsed / batch * 1e6)
        batch *= 4


def run_queues(sizes: tuple[int, ...]) -> list[QueueResult]:
    return [bench_queue(cls, n) for n in sizes for cls in QUEUES]


def print_table(title: str, header: list[str], rows: list[list[str]]) -> None:
    print(f"\n{title}\n")
    print("| " + " | ".join(header) + " |")
    print("|" + "|".join("---:" for _ in header) + "|")
    for row in rows:
        print("| " + " | ".join(row) + " |")


def queue_table(results: list[QueueResult]) -> list[list[str]]:
    by_n: dict[int, dict[str, float]] = {}
    for r in results:
        by_n.setdefault(r.n, {})[r.structure] = r.us_per_op
    names = [cls.name for cls in QUEUES]
    return [[f"{n:,}", *(f"{by_n[n][name]:.2f}" for name in names)] for n in sorted(by_n)]


def _timed(label: str, fn: Callable[[], None]) -> None:
    start = time.perf_counter()
    fn()
    print(f"\n({label}: {time.perf_counter() - start:.1f} s)", file=sys.stderr)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Timer-queue data-structure benchmark")
    parser.add_argument("--quick", action="store_true", help="small sizes only")
    args = parser.parse_args(argv)
    sizes = QUICK_SIZES if args.quick else FULL_SIZES

    def queues() -> None:
        results = run_queues(sizes)
        print_table(
            "push + pop-min, microseconds per operation (queue size stays n)",
            ["n", *(cls.name for cls in QUEUES)],
            queue_table(results),
        )

    _timed("queues", queues)


if __name__ == "__main__":
    main()
