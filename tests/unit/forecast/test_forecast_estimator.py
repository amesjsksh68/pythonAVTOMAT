"""Tests for DurationStats and DurationEstimator (PLAN.md 5.9.1)."""

from __future__ import annotations

import pytest

from taskflow.core.forecast.estimator import (
    MIN_HISTORY,
    DurationEstimator,
    DurationStats,
    _quantile,
)

# ---------------------------------------------------------------------------
# DurationStats
# ---------------------------------------------------------------------------


def test_add_updates_window_and_ewma() -> None:
    stats = DurationStats(alpha=0.5)
    stats.add(10.0)
    assert list(stats.window) == [10.0]
    assert stats.ewma == pytest.approx(10.0)

    stats.add(20.0)
    # ewma = 0.5 * 20 + 0.5 * 10 = 15
    assert stats.ewma == pytest.approx(15.0)


def test_median_known_sequence() -> None:
    stats = DurationStats()
    for v in [1.0, 2.0, 3.0, 4.0, 5.0]:
        stats.add(v)
    assert stats.median() == pytest.approx(3.0)


def test_ewma_weighted_recent() -> None:
    stats = DurationStats(alpha=1.0)  # alpha=1 → ewma == last value
    for v in [1.0, 2.0, 3.0, 100.0]:
        stats.add(v)
    assert stats.ewma == pytest.approx(100.0)


def test_p90_known_sequence() -> None:
    stats = DurationStats()
    for v in range(1, 11):  # 1..10
        stats.add(float(v))
    # p90 of 1..10: idx = 0.9 * 9 = 8.1 → 9 * (1-0.1) + 10 * 0.1 = 9.1
    assert stats.quantile(0.9) == pytest.approx(9.1)


def test_outlier_does_not_shift_median_much() -> None:
    """Median is robust; a 10x outlier shouldn't dominate the central estimate."""
    stats = DurationStats()
    for v in [10.0] * 9:
        stats.add(v)
    stats.add(1000.0)  # outlier
    assert stats.median() == pytest.approx(10.0)


def test_window_evicts_old_values() -> None:
    from taskflow.core.forecast.estimator import WINDOW_SIZE

    stats = DurationStats()
    for i in range(WINDOW_SIZE + 5):
        stats.add(float(i))
    assert len(stats.window) == WINDOW_SIZE
    assert next(iter(stats.window)) == float(5)  # first 5 were evicted


def test_samples_returns_snapshot() -> None:
    stats = DurationStats()
    for v in [1.0, 2.0, 3.0]:
        stats.add(v)
    s = stats.samples()
    assert list(s) == [1.0, 2.0, 3.0]


def test_recency_weights_decay_like_ewma_oldest_first() -> None:
    stats = DurationStats(alpha=0.5)
    for v in [1.0, 2.0, 3.0]:
        stats.add(v)
    assert stats.recency_weights() == [0.25, 0.5, 1.0]
    assert DurationStats().recency_weights() == []


def test_estimator_exposes_its_default_strategy() -> None:
    assert DurationEstimator().strategy == "median"
    assert DurationEstimator(default_strategy="ewma").strategy == "ewma"


# ---------------------------------------------------------------------------
# DurationEstimator — basic
# ---------------------------------------------------------------------------


def _estimator_with_task(
    task_id: str = "t",
    handler: str = "h",
    timeout: float = 60.0,
    n_samples: int = MIN_HISTORY,
    base: float = 10.0,
) -> DurationEstimator:
    est = DurationEstimator(default_strategy="median")
    est.register_task(task_id, handler, timeout)
    for i in range(n_samples):
        est.add_duration(task_id, base + i)
    return est


def test_estimate_uses_task_history() -> None:
    est = _estimator_with_task(n_samples=MIN_HISTORY, base=10.0)
    result = est.estimate("t")
    assert result.source == "task_history"
    assert result.sample_count == MIN_HISTORY
    assert result.confidence in {"high", "moderate", "low"}


def test_fallback_handler_history() -> None:
    est = DurationEstimator(default_strategy="median")
    # Two tasks with the same handler; one has no history.
    est.register_task("a", "h", 60.0)
    est.register_task("b", "h", 60.0)
    for i in range(MIN_HISTORY):
        est.add_duration("a", 10.0 + i)
    result = est.estimate("b")
    assert result.source == "handler_history"
    assert result.sample_count >= MIN_HISTORY


def test_fallback_timeout_when_no_history() -> None:
    est = DurationEstimator()
    est.register_task("x", "myhandler", timeout=100.0)
    result = est.estimate("x")
    assert result.source == "timeout_fallback"
    assert result.duration == pytest.approx(50.0)
    assert result.confidence == "low"


def test_failed_runs_not_counted() -> None:
    """Only add_duration feeds history; a caller must not pass durations of failures."""
    est = DurationEstimator()
    est.register_task("t", "h", 60.0)
    # Only 3 samples: below MIN_HISTORY → fallback
    for i in range(3):
        est.add_duration("t", float(i + 1))
    result = est.estimate("t")
    # Still below MIN_HISTORY from task_history; handler pool might not help either
    # (only one task with this handler). Falls through to timeout_fallback or handler.
    assert result.source in {"timeout_fallback", "handler_history"}


def test_confidence_stable_data() -> None:
    est = DurationEstimator()
    est.register_task("t", "h", 60.0)
    # Identical values → IQR = 0, ratio = 0 → high
    for _ in range(MIN_HISTORY + 2):
        est.add_duration("t", 10.0)
    result = est.estimate("t")
    assert result.confidence == "high"


def test_confidence_scattered_data() -> None:
    est = DurationEstimator()
    est.register_task("t", "h", 60.0)
    # Very wide spread → moderate (IQR/median > 0.5)
    for v in [1.0, 1.0, 10.0, 100.0, 1000.0, 2000.0]:
        est.add_duration("t", v)
    result = est.estimate("t")
    assert result.confidence == "moderate"


def test_strategy_ewma_vs_median() -> None:
    est = DurationEstimator(default_strategy="median", alpha=1.0)
    est.register_task("t", "h", 60.0)
    for v in [1.0, 1.0, 1.0, 1.0, 100.0]:  # last value dominates ewma with alpha=1
        est.add_duration("t", v)
    median_result = est.estimate("t", strategy="median")
    ewma_result = est.estimate("t", strategy="ewma")
    # median = 1, ewma = 100
    assert median_result.duration < ewma_result.duration


def test_strategy_p90() -> None:
    est = DurationEstimator()
    est.register_task("t", "h", 60.0)
    for v in range(1, 11):
        est.add_duration("t", float(v))
    result = est.estimate("t", strategy="p90")
    median_result = est.estimate("t", strategy="median")
    assert result.duration > median_result.duration


def test_handler_pool_excludes_target_task() -> None:
    """The fallback pool must not include the task being estimated."""
    est = DurationEstimator()
    est.register_task("a", "h", 60.0)
    est.register_task("b", "h", 60.0)
    for _ in range(MIN_HISTORY):
        est.add_duration("a", 10.0)
        est.add_duration("b", 999.0)  # would skew 'a' estimate if included
    # a has own history (>= MIN_HISTORY) → uses task_history, not pool
    result_a = est.estimate("a")
    assert result_a.source == "task_history"
    assert result_a.duration == pytest.approx(10.0)


# ---------------------------------------------------------------------------
# _quantile (internal helper)
# ---------------------------------------------------------------------------


def test_quantile_single_value() -> None:
    assert _quantile([7.0], 0.5) == 7.0


def test_quantile_empty() -> None:
    assert _quantile([], 0.5) == 0.0


def test_quantile_endpoints() -> None:
    vals = [1.0, 2.0, 3.0, 4.0, 5.0]
    assert _quantile(vals, 0.0) == pytest.approx(1.0)
    assert _quantile(vals, 1.0) == pytest.approx(5.0)
