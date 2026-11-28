"""Heuristic estimate of remaining time for a running task (PLAN.md 5.9.2).

The basic heuristic prevents the remaining estimate from collapsing to zero
for a task that has already run past its median duration, which would cause
the simulator to under-predict the pipeline finish time.

Stage 5b adds a conditional empirical estimate (T - t | T > t) that uses the
historical tail to give a data-driven answer.  This module holds the basic
heuristic; both are compared by MAE in benchmarks/forecast_accuracy.py.
"""

from __future__ import annotations


def heuristic_remaining(elapsed: float, estimate: float, k: float = 0.25) -> float:
    """max(estimate - elapsed, k * estimate).

    If the task is ahead of schedule (elapsed < estimate), use the difference.
    If it has already run longer than the estimate, use k * estimate as a
    floor: the task is probably about to finish, but not necessarily right now.
    ``k=0.25`` means "at least 25% of the median" for a slow-running task.
    """
    return max(estimate - elapsed, k * estimate)
