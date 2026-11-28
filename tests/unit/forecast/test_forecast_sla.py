"""Tests for SlaTracker (PLAN.md 5.9.6)."""

from __future__ import annotations

from taskflow.core.forecast.sla import SlaState, SlaTracker


def _tracker(
    deadline: float = 100.0,
    recovered_margin: float = 10.0,
    renotify_delta: float = 20.0,
) -> SlaTracker:
    return SlaTracker(
        deadline=deadline,
        recovered_margin_sec=recovered_margin,
        renotify_delta_sec=renotify_delta,
    )


# ---------------------------------------------------------------------------
# Entry and exit
# ---------------------------------------------------------------------------


def test_ok_when_forecast_before_deadline() -> None:
    t = _tracker()
    result = t.check(90.0, confidence="high")
    assert result.action is None
    assert t.state is SlaState.OK


def test_risk_when_forecast_after_deadline() -> None:
    t = _tracker()
    result = t.check(110.0, confidence="high")
    assert result.action == "risk"
    assert result.late_by == 10.0
    assert t.state is SlaState.AT_RISK


def test_recovered_after_sufficient_improvement() -> None:
    t = _tracker(deadline=100.0, recovered_margin=10.0)
    t.check(110.0, confidence="high")  # enter AT_RISK
    result = t.check(88.0, confidence="high")  # 100 - 10 = 90, forecast < 90 → recover
    assert result.action == "recovered"
    assert t.state is SlaState.OK


def test_no_recovery_inside_margin() -> None:
    """forecast = deadline - margin + 1 is not enough to recover."""
    t = _tracker(deadline=100.0, recovered_margin=10.0)
    t.check(110.0, confidence="high")
    result = t.check(91.0, confidence="high")  # 91 > 90 → still AT_RISK
    assert result.action is None
    assert t.state is SlaState.AT_RISK


# ---------------------------------------------------------------------------
# No spam when oscillating around deadline
# ---------------------------------------------------------------------------


def test_no_spam_small_oscillation() -> None:
    """Small oscillations around the deadline must not trigger repeated alerts."""
    t = _tracker(deadline=100.0, renotify_delta=20.0)
    t.check(101.0, confidence="high")  # enter AT_RISK, late_by=1
    # small growth by 5 — below renotify_delta=20 → no re-alert
    result = t.check(106.0, confidence="high")
    assert result.action is None


def test_renotify_after_large_increase() -> None:
    t = _tracker(deadline=100.0, renotify_delta=20.0)
    t.check(101.0, confidence="high")  # enter AT_RISK, last_notified=1
    result = t.check(125.0, confidence="high")  # late_by=25 >= 1+20=21 → re-notify
    assert result.action == "risk"
    assert result.late_by == 25.0


def test_re_enter_after_recovery() -> None:
    """After recovery, the tracker can enter AT_RISK again."""
    t = _tracker(deadline=100.0, recovered_margin=10.0)
    t.check(110.0, confidence="high")  # AT_RISK
    t.check(80.0, confidence="high")  # recovered
    result = t.check(105.0, confidence="high")  # AT_RISK again
    assert result.action == "risk"
    assert t.state is SlaState.AT_RISK


# ---------------------------------------------------------------------------
# preliminary flag
# ---------------------------------------------------------------------------


def test_preliminary_flag_set_on_low_confidence() -> None:
    t = _tracker()
    result = t.check(110.0, confidence="low")
    assert result.action == "risk"
    assert result.preliminary is True


def test_preliminary_false_on_high_confidence() -> None:
    t = _tracker()
    result = t.check(110.0, confidence="high")
    assert result.preliminary is False


def test_low_confidence_does_not_suppress_alert() -> None:
    """preliminary=True still fires the alert (PLAN.md 5.9.6)."""
    t = _tracker()
    result = t.check(110.0, confidence="low")
    assert result.action == "risk"
