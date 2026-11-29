"""Smoke tests for benchmarks/structures.py: the structures agree, the runner runs."""

from __future__ import annotations

import random
from pathlib import Path

import pytest
from benchmarks.structures import (
    CANCEL_VARIANTS,
    FIRST_BATCH,
    QUEUES,
    TimerQueue,
    bench_cancel,
    bench_queue,
    plot_cancels,
    plot_queues,
)


@pytest.mark.parametrize("cls", QUEUES, ids=lambda c: c.name)
def test_queue_pops_in_time_order(cls: type[TimerQueue]):
    rng = random.Random(1)
    times = [rng.random() for _ in range(200)]
    queue = cls(times[:100])
    for t in times[100:]:
        queue.push(t)

    popped = [queue.pop_min() for _ in range(200)]

    assert popped == sorted(times)


@pytest.mark.parametrize("cls", QUEUES, ids=lambda c: c.name)
def test_bench_queue_reports_per_op_time(cls: type[TimerQueue]):
    result = bench_queue(cls, n=100, min_time=0.0)

    assert result.structure == cls.name
    assert result.ops == FIRST_BATCH  # min_time=0: the first batch is already enough
    assert result.us_per_op > 0


def test_bench_queue_grows_batches_until_min_time():
    result = bench_queue(QUEUES[0], n=100, min_time=0.01)

    assert result.ops > FIRST_BATCH
    assert result.ops * result.us_per_op / 1e6 >= 0.01


@pytest.mark.parametrize("variant", list(CANCEL_VARIANTS))
def test_every_cancel_variant_drains_exactly_the_live_keys(variant: str):
    result = bench_cancel(variant, n=200, rounds=3)

    assert result.drained == 200  # dead entries are never handed out


def test_compaction_bounds_the_heap_and_its_absence_does_not():
    compact = bench_cancel("lazy+compact", n=500, rounds=6)
    lazy = bench_cancel("lazy only", n=500, rounds=6)
    eager = bench_cancel("eager", n=500, rounds=6)

    assert eager.peak_heap == 500  # nothing dead is ever kept
    # Garbage is rebuilt away as soon as it outnumbers the live entries.
    assert 500 < compact.peak_heap <= 2 * 500
    assert lazy.peak_heap == 500 * 7  # every reschedule leaves one dead entry behind


def test_charts_are_written_as_png(tmp_path: Path):
    queues = [bench_queue(cls, n, min_time=0.0) for n in (100, 1000) for cls in QUEUES]
    cancels = [bench_cancel(v, n, rounds=2) for n in (100, 200) for v in CANCEL_VARIANTS]

    paths = [plot_queues(queues, tmp_path), plot_cancels(cancels, tmp_path)]

    for path in paths:
        assert path.parent == tmp_path
        assert path.read_bytes()[1:4] == b"PNG"  # the signature is byte 0x89, then "PNG"
