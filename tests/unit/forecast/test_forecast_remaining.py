"""Tests for remaining-time estimators (PLAN.md 5.9.2)."""

from __future__ import annotations

import pytest

from taskflow.core.forecast.remaining import (
    conditional_remaining,
    heuristic_remaining,
)

# ---------------------------------------------------------------------------
# heuristic_remaining
# ---------------------------------------------------------------------------


def test_heuristic_ahead_of_schedule() -> None:
    # elapsed=5, estimate=10 → 10-5=5 > 0.25*10=2.5
    assert heuristic_remaining(5.0, 10.0) == pytest.approx(5.0)


def test_heuristic_past_estimate() -> None:
    # elapsed=15, estimate=10 → max(-5, 2.5) = 2.5
    assert heuristic_remaining(15.0, 10.0) == pytest.approx(2.5)


def test_heuristic_exactly_at_estimate() -> None:
    # elapsed=10, estimate=10 → max(0, 2.5) = 2.5
    assert heuristic_remaining(10.0, 10.0) == pytest.approx(2.5)


def test_heuristic_custom_k() -> None:
    assert heuristic_remaining(20.0, 10.0, k=0.1) == pytest.approx(1.0)


# ---------------------------------------------------------------------------
# conditional_remaining - PLAN.md checklist example
# ---------------------------------------------------------------------------

# History: 10, 12, 15, 20, 30, 50, 100; elapsed=40 → tails 10 and 60, median 35
_SAMPLES = [10, 12, 15, 20, 30, 50, 100]


def test_conditional_plan_example() -> None:
    # PLAN.md checklist: history 10,12,15,20,30,50,100; elapsed=40
    # → survivors: 50 (tail 10), 100 (tail 60); sorted tails [10, 60], median=35
    result = conditional_remaining(40.0, _SAMPLES, min_tail=2)
    assert result == pytest.approx(35.0)


def test_conditional_fallback_too_few_tails() -> None:
    # Only 50 and 100 survive elapsed=40 when min_tail=3 → None (not enough data)
    assert conditional_remaining(40.0, _SAMPLES, min_tail=3) is None


def test_conditional_fallback_min_tail_two() -> None:
    # Explicitly show min_tail=2 gives a result
    result = conditional_remaining(40.0, _SAMPLES, min_tail=2)
    assert result == pytest.approx(35.0)


def test_conditional_all_too_short_returns_none() -> None:
    assert conditional_remaining(200.0, _SAMPLES) is None


def test_conditional_all_survivors() -> None:
    # elapsed=0: all samples qualify; median of [10,12,15,20,30,50,100] = 20
    result = conditional_remaining(0.0, _SAMPLES)
    assert result == pytest.approx(20.0)


def test_conditional_single_survivor_below_min_tail() -> None:
    # Only 100 > 90, min_tail=2 → None
    assert conditional_remaining(90.0, _SAMPLES, min_tail=2) is None


def test_conditional_single_survivor_allowed() -> None:
    # Only 100 > 90, min_tail=1 → tail 10
    result = conditional_remaining(90.0, _SAMPLES, min_tail=1)
    assert result == pytest.approx(10.0)


def test_conditional_empty_samples() -> None:
    assert conditional_remaining(5.0, [], min_tail=1) is None


def test_conditional_tail_values_correct() -> None:
    # elapsed=25; survivors: 30 (tail 5), 50 (tail 25), 100 (tail 75)
    # sorted tails: [5, 25, 75] → median = 25
    result = conditional_remaining(25.0, _SAMPLES, min_tail=3)
    assert result == pytest.approx(25.0)
