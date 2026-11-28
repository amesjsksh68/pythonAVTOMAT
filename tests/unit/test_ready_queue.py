"""Ready queue and priority policies."""

import pytest

from taskflow.core.coordinator import ReadyQueue
from taskflow.core.policies import fifo


def test_fifo_key_is_readiness_order() -> None:
    assert fifo("anything", 7) == 7


def test_fifo_pops_in_push_order_regardless_of_names_and_runs() -> None:
    queue = ReadyQueue()
    for run_id, task in [(2, "zeta"), (1, "alpha"), (3, "mid"), (1, "beta")]:
        queue.push(run_id, task)

    popped = [(i.pipeline_run_id, i.task_id) for i in (queue.pop() for _ in range(4))]

    assert popped == [(2, "zeta"), (1, "alpha"), (3, "mid"), (1, "beta")]
    assert len(queue) == 0
    with pytest.raises(IndexError):
        queue.pop()


def test_custom_policy_orders_by_key_and_breaks_ties_fifo() -> None:
    urgency = {"low": 3.0, "high": 1.0, "high2": 1.0}
    queue = ReadyQueue(lambda task, seq: urgency[task])
    for task in ["low", "high", "high2"]:
        queue.push(1, task)

    assert [queue.pop().task_id for _ in range(3)] == ["high", "high2", "low"]


def test_push_returns_item_with_key_and_seq() -> None:
    queue = ReadyQueue()

    first = queue.push(1, "a1")
    second = queue.push(1, "a2")

    assert (first.priority, first.seq) == (0, 0)
    assert (second.priority, second.seq) == (1, 1)
    assert len(queue) == 2
