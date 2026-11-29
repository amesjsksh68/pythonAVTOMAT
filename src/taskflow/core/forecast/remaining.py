"""Estimates of remaining time for a running task (PLAN.md 5.9.2).

Two approaches, compared by MAE in ``benchmarks/forecast_accuracy.py``:

``heuristic_remaining``
    max(estimate - elapsed, k * estimate).  Simple floor so the remaining
    time never collapses to zero even when the task outruns its estimate.

``conditional_remaining``
    Empirical E[T - t | T > t]: filter historical durations to those longer
    than ``elapsed``, return the median of their tails.  Returns ``None`` when
    fewer than ``min_tail`` samples qualify; the caller falls back to the
    heuristic.  Preserves the shape of the tail distribution, not just a
    point estimate from the full window.

``overrun_remaining``
    For a task that has already run longer than every duration in its history:
    assume at least as much again is left, capped by the time until its timeout.
    The heuristic's floor (``k * estimate``) suits a task that is a little late,
    but a task far outside its history is in some abnormal mode, and the floor
    would keep saying "almost done" however long it hangs.
"""

from __future__ import annotations

from collections.abc import Sequence


def heuristic_remaining(elapsed: float, estimate: float, k: float = 0.25) -> float:
    """max(estimate - elapsed, k * estimate).

    If the task is ahead of schedule (elapsed < estimate), use the difference.
    If it has already run longer than the estimate, use k * estimate as a
    floor: the task is probably about to finish, but not necessarily right now.
    ``k=0.25`` means "at least 25% of the median" for a slow-running task.
    """
    return max(estimate - elapsed, k * estimate)


def conditional_remaining(
    elapsed: float,
    samples: Sequence[float],
    min_tail: int = 3,
) -> float | None:
    """Empirical conditional remaining time: E[T - t | T > t].

    Keeps only historical durations longer than ``elapsed`` (runs that
    "survived" past the current point), computes the leftover portion
    ``d - elapsed`` for each, and returns the median of those tails.

    Returns ``None`` when fewer than ``min_tail`` samples qualify so the
    caller can fall back to ``heuristic_remaining``.  The minimum of 3
    prevents a noisy estimate from a single outlier.
    """
    tails = sorted(d - elapsed for d in samples if d > elapsed)
    if len(tails) < min_tail:
        return None
    return _quantile(tails, 0.5)


def overrun_remaining(elapsed: float, timeout: float) -> float:
    """Remaining time of a task running past its whole history: min(elapsed, timeout - elapsed).

    "As much again as it has already run" grows with ``elapsed``, so the longer a
    task hangs the later the forecast moves: an SLA alert can fire while there is
    still time to act, instead of after the task finally finishes. The task cannot
    outlive its timeout (the attempt is cancelled then), hence the cap; a retry
    after that is a new attempt the forecaster sees as a separate event.
    """
    return max(0.0, min(elapsed, timeout - elapsed))


def is_overrun(elapsed: float, samples: Sequence[float], estimate: float) -> bool:
    """Whether the task has run longer than anything we know about it.

    With history: longer than its longest recorded run. Without (the estimate came
    from the handler pool or the timeout fallback): longer than the estimate.
    """
    longest = max(samples) if samples else estimate
    return elapsed > longest


def _quantile(sorted_values: list[float], q: float) -> float:
    """Linear-interpolation quantile (Type 7). Expects a pre-sorted list."""
    n = len(sorted_values)
    if n == 0:
        return 0.0
    if n == 1:
        return sorted_values[0]
    idx = q * (n - 1)
    lo = int(idx)
    hi = min(lo + 1, n - 1)
    frac = idx - lo
    return sorted_values[lo] * (1 - frac) + sorted_values[hi] * frac
