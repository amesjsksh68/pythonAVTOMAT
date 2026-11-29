"""Smoke tests for benchmarks/structures.py: the structures agree, the runner runs."""

from __future__ import annotations

import random

import pytest
from benchmarks.structures import FIRST_BATCH, QUEUES, TimerQueue, bench_queue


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
