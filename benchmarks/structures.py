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

Second part, cancellation. Removing an arbitrary entry from a binary heap is O(n): find
it, then restore heap order. ``Scheduler`` only flags it (lazy deletion) and rebuilds
the heap once garbage passes half of it (compaction). Workload ("reschedule storm"): n
keys, then every key is rescheduled ``RESCHEDULE_ROUNDS`` times to a random moment, then
the heap is drained. Compared:

- ``lazy+compact`` — the real ``Scheduler``;
- ``lazy only``    — the same ``Scheduler`` with compaction switched off;
- ``eager``        — ``list.remove`` + ``heapify`` on every cancel.

Reported: total time and the peak physical heap size (dead entries included), which is
what lazy deletion without compaction pays in memory.

Usage::

    uv run python -m benchmarks.structures            # 10^3 .. 10^6 + charts
    uv run python -m benchmarks.structures --quick    # 10^3 .. 10^4, a few seconds
    uv run python -m benchmarks.structures --no-plot  # tables only

Charts go to ``benchmarks/results/`` (the PNGs the README shows).
"""

from __future__ import annotations

import argparse
import bisect
import heapq
import itertools
import random
import sys
import time
from abc import ABC, abstractmethod
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import ClassVar, Protocol

# Allow ``python -m benchmarks.structures`` from the repo root.
sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from taskflow.core.clock import RealClock
from taskflow.core.scheduler import DEFAULT_COMPACT_MIN_GARBAGE, Scheduler

FULL_SIZES = (1_000, 10_000, 100_000, 1_000_000)
QUICK_SIZES = (1_000, 10_000)
MIN_BATCH_SEC = 0.2
"""A measurement counts only once one batch of operations takes at least this long."""
FIRST_BATCH = 16
MAX_BATCH = 1 << 20

LAZY_FULL_SIZES = (1_000, 10_000, 100_000)
LAZY_QUICK_SIZES = (1_000, 10_000)
RESCHEDULE_ROUNDS = 10
EAGER_BUDGET = 20_000_000
"""Eager deletion runs only while n * n * rounds stays below this: it is O(n) per cancel
with Python-level comparisons, and at 10^4 keys it would take minutes."""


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


class Reschedulable(Protocol):
    """What the cancellation benchmark needs; ``Scheduler`` already has all of it."""

    @property
    def heap_size(self) -> int: ...

    def schedule(self, key: str, run_at: float) -> None: ...

    def pop_due(self, now: float) -> str | None: ...


class EagerHeap:
    """A heap that removes a cancelled tick at once: O(n) find + O(n) ``heapify``."""

    def __init__(self) -> None:
        self._heap: list[tuple[float, int, str]] = []
        self._live: dict[str, tuple[float, int, str]] = {}
        self._seq = itertools.count()

    @property
    def heap_size(self) -> int:
        return len(self._heap)

    def schedule(self, key: str, run_at: float) -> None:
        old = self._live.pop(key, None)
        if old is not None:
            self._heap.remove(old)
            heapq.heapify(self._heap)
        item = (run_at, next(self._seq), key)
        heapq.heappush(self._heap, item)
        self._live[key] = item

    def pop_due(self, now: float) -> str | None:
        if not self._heap or self._heap[0][0] > now:
            return None
        _, _, key = heapq.heappop(self._heap)
        del self._live[key]
        return key


async def _never_called(key: str) -> None:
    """``on_due`` stub: the benchmark drains with ``pop_due``, the loop never runs."""


def _scheduler(*, compaction: bool) -> Scheduler:
    garbage = DEFAULT_COMPACT_MIN_GARBAGE if compaction else sys.maxsize
    return Scheduler(RealClock(), _never_called, compact_min_garbage=garbage)


CANCEL_VARIANTS: dict[str, Callable[[], Reschedulable]] = {
    "lazy+compact": lambda: _scheduler(compaction=True),
    "lazy only": lambda: _scheduler(compaction=False),
    "eager": EagerHeap,
}


@dataclass(frozen=True)
class CancelResult:
    variant: str
    n: int
    seconds: float
    peak_heap: int
    drained: int


def bench_cancel(
    variant: str, n: int, rounds: int = RESCHEDULE_ROUNDS, seed: int = 0
) -> CancelResult:
    """n keys, each rescheduled ``rounds`` times, then the whole heap drained.

    Two passes over the same workload: a timed one, and an untimed one that reads the
    heap size after every call. Reading it only between rounds would be cheaper but
    wrong: compaction fires on the last cancel of a round (that is when garbage first
    exceeds half the heap), so a between-rounds sample always sees a freshly rebuilt
    heap and misses the ~2n peak just before it.
    """
    rng = random.Random(seed)
    keys = [f"k{i}" for i in range(n)]
    times = [[rng.random() for _ in keys] for _ in range(rounds + 1)]

    queue = CANCEL_VARIANTS[variant]()
    start = time.perf_counter()
    for round_times in times:
        for key, t in zip(keys, round_times, strict=True):
            queue.schedule(key, t)
    drained = 0
    while queue.pop_due(float("inf")) is not None:
        drained += 1
    seconds = time.perf_counter() - start

    queue = CANCEL_VARIANTS[variant]()
    peak = 0
    for round_times in times:
        for key, t in zip(keys, round_times, strict=True):
            queue.schedule(key, t)
            peak = max(peak, queue.heap_size)
    return CancelResult(variant, n, seconds, peak, drained)


def run_cancels(sizes: tuple[int, ...]) -> list[CancelResult]:
    return [
        bench_cancel(variant, n)
        for n in sizes
        for variant in CANCEL_VARIANTS
        if variant != "eager" or n * n * RESCHEDULE_ROUNDS <= EAGER_BUDGET
    ]


def cancel_table(results: list[CancelResult]) -> list[list[str]]:
    by_n: dict[int, dict[str, CancelResult]] = {}
    for r in results:
        by_n.setdefault(r.n, {})[r.variant] = r
    rows: list[list[str]] = []
    for n in sorted(by_n):
        cells = [f"{n:,}"]
        for variant in CANCEL_VARIANTS:
            cell = by_n[n].get(variant)
            cells.append("n/a" if cell is None else f"{cell.seconds:.3f} s / {cell.peak_heap:,}")
        rows.append(cells)
    return rows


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


def plot_queues(results: list[QueueResult], out_dir: Path | None = None) -> Path:
    from benchmarks.plotting import RESULTS_DIR, line_chart, new_figure, save

    fig, (ax,) = new_figure()
    series = {
        cls.name: [(r.n, r.us_per_op) for r in results if r.structure == cls.name] for cls in QUEUES
    }
    line_chart(
        ax,
        series,
        title="Timer queue: push + pop-min at size n",
        xlabel="queue size n",
        ylabel="microseconds per operation",
    )
    return save(fig, "structures_queue.png", out_dir or RESULTS_DIR)


def plot_cancels(results: list[CancelResult], out_dir: Path | None = None) -> Path:
    from benchmarks.plotting import RESULTS_DIR, line_chart, new_figure, save

    fig, (time_ax, size_ax) = new_figure(ncols=2)

    def series(value: Callable[[CancelResult], float]) -> dict[str, list[tuple[float, float]]]:
        return {v: [(r.n, value(r)) for r in results if r.variant == v] for v in CANCEL_VARIANTS}

    line_chart(
        time_ax,
        series(lambda r: r.seconds),
        title=f"Reschedule storm ({RESCHEDULE_ROUNDS} rounds): time",
        xlabel="live keys n",
        ylabel="seconds, total",
    )
    line_chart(
        size_ax,
        series(lambda r: r.peak_heap),
        title="Peak heap size (dead entries included)",
        xlabel="live keys n",
        ylabel="entries",
    )
    return save(fig, "structures_cancel.png", out_dir or RESULTS_DIR)


def _timed(label: str, fn: Callable[[], None]) -> None:
    start = time.perf_counter()
    fn()
    print(f"\n({label}: {time.perf_counter() - start:.1f} s)", file=sys.stderr)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Timer-queue data-structure benchmark")
    parser.add_argument("--quick", action="store_true", help="small sizes only")
    parser.add_argument("--no-plot", action="store_true", help="print tables only")
    args = parser.parse_args(argv)
    sizes = QUICK_SIZES if args.quick else FULL_SIZES

    def queues() -> None:
        results = run_queues(sizes)
        print_table(
            "push + pop-min, microseconds per operation (queue size stays n)",
            ["n", *(cls.name for cls in QUEUES)],
            queue_table(results),
        )
        if not args.no_plot:
            print(f"chart: {plot_queues(results)}")

    def cancels() -> None:
        results = run_cancels(LAZY_QUICK_SIZES if args.quick else LAZY_FULL_SIZES)
        print_table(
            f"reschedule storm ({RESCHEDULE_ROUNDS} rounds): total time / peak heap size",
            ["n keys", *CANCEL_VARIANTS],
            cancel_table(results),
        )
        if not args.no_plot:
            print(f"chart: {plot_cancels(results)}")

    _timed("queues", queues)
    _timed("cancellation", cancels)


if __name__ == "__main__":
    main()
