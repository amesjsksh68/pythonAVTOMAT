"""Tests for remaining-time estimators (PLAN.md 5.9.2)."""

from __future__ import annotations

import pytest

from taskflow.core.forecast.remaining import (
    conditional_remaining,
    heuristic_remaining,
    is_overrun,
    overrun_remaining,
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


def test_conditional_quantile_follows_q() -> None:
    # elapsed=0: tails are the samples; their 0.9 quantile (Type 7) is 70 + 0.4 * 30.
    assert conditional_remaining(0.0, _SAMPLES, q=0.9) == pytest.approx(70.0)


def test_conditional_weighted_median_follows_the_heavy_samples() -> None:
    # Three old runs of 10 s, two recent of 100 s; recency weights favour the recent.
    samples = [10.0, 10.0, 10.0, 100.0, 100.0]
    plain = conditional_remaining(0.0, samples)
    weighted = conditional_remaining(0.0, samples, weights=[0.1, 0.1, 0.1, 1.0, 1.0])
    assert plain == pytest.approx(10.0)
    assert weighted == pytest.approx(100.0)


def test_conditional_weights_only_count_survivors() -> None:
    # The heavy short run has already been outlived, so it cannot pull the tail down.
    weighted = conditional_remaining(
        20.0, [10.0, 30.0, 40.0, 50.0], min_tail=3, weights=[100.0, 1.0, 1.0, 1.0]
    )
    assert weighted == pytest.approx(20.0)  # tails 10, 20, 30: weighted median 20


def test_conditional_weights_must_match_samples() -> None:
    with pytest.raises(ValueError, match="shorter"):
        conditional_remaining(0.0, [1.0, 2.0, 3.0], weights=[1.0, 1.0])


# ---------------------------------------------------------------------------
# overrun_remaining / is_overrun
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("elapsed", "expected"),
    [(40.0, 40.0), (600.0, 600.0), (3000.0, 3000.0)],
)
def test_overrun_assumes_as_much_again_as_already_ran(elapsed: float, expected: float) -> None:
    # The longer the task hangs, the more is left: the forecast moves later with it.
    assert overrun_remaining(elapsed, timeout=7200.0) == pytest.approx(expected)


def test_overrun_is_capped_by_the_timeout() -> None:
    # 400 s into a 600 s timeout: at most 200 s are left, whatever the rule says.
    assert overrun_remaining(400.0, timeout=600.0) == pytest.approx(200.0)


def test_overrun_is_never_negative_past_the_timeout() -> None:
    # The attempt is about to be cancelled; the timer may read a hair past the limit.
    assert overrun_remaining(601.0, timeout=600.0) == 0.0


def test_is_overrun_compares_with_the_longest_recorded_run() -> None:
    samples = [55.0, 60.0, 65.0]
    assert not is_overrun(65.0, samples, estimate=60.0)
    assert is_overrun(65.1, samples, estimate=60.0)


def test_is_overrun_without_history_compares_with_the_estimate() -> None:
    # No samples of its own: the estimate came from the handler pool or timeout / 2.
    assert not is_overrun(30.0, [], estimate=30.0)
    assert is_overrun(31.0, [], estimate=30.0)
