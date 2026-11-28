"""SLA state machine with hysteresis (PLAN.md 5.9.6).

Two separate thresholds prevent alert spam:
  Entry  (OK -> AT_RISK):       forecast > deadline  (late_by > 0)
  Exit   (AT_RISK -> OK):       forecast < deadline - recovered_margin_sec
  Re-notify (while AT_RISK):    late_by grew by >= renotify_delta_sec

The asymmetric thresholds are a classic hysteresis pattern — the system must
recover by more than it needs to enter AT_RISK, so a forecast oscillating
just around the deadline never toggles the alert twice.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum, auto
from typing import Literal


class SlaState(Enum):
    OK = auto()
    AT_RISK = auto()


@dataclass
class SlaCheckResult:
    """What the SlaTracker wants the Forecaster to publish."""

    action: Literal["risk", "recovered", None]
    late_by: float = 0.0
    preliminary: bool = False


@dataclass
class SlaTracker:
    """Per-pipeline SLA tracker with hysteresis.

    ``recovered_margin_sec`` sets how far below the deadline the forecast
    must fall before we report recovery (default: 2 minutes).
    ``renotify_delta_sec`` sets how much the lateness must grow before we
    re-fire the alert while already AT_RISK (default: 5 minutes).
    """

    deadline: float
    recovered_margin_sec: float = 120.0
    renotify_delta_sec: float = 300.0

    _state: SlaState = field(default=SlaState.OK, init=False)
    _last_notified_late_by: float = field(default=0.0, init=False)

    def check(
        self,
        forecast_finish_at: float,
        *,
        confidence: Literal["high", "moderate", "low"],
    ) -> SlaCheckResult:
        """Evaluate the new forecast and return the action to take (if any).

        ``preliminary=True`` is set when ``confidence == "low"`` (little history),
        but the alert is not suppressed — it is passed on with a warning label.
        """
        late_by = forecast_finish_at - self.deadline
        preliminary = confidence == "low"

        if self._state is SlaState.OK:
            if late_by > 0:
                self._state = SlaState.AT_RISK
                self._last_notified_late_by = late_by
                return SlaCheckResult(action="risk", late_by=late_by, preliminary=preliminary)
        else:  # AT_RISK
            if late_by <= -self.recovered_margin_sec:
                self._state = SlaState.OK
                self._last_notified_late_by = 0.0
                return SlaCheckResult(action="recovered")
            if late_by - self._last_notified_late_by >= self.renotify_delta_sec:
                self._last_notified_late_by = late_by
                return SlaCheckResult(action="risk", late_by=late_by, preliminary=preliminary)

        return SlaCheckResult(action=None)

    @property
    def state(self) -> SlaState:
        return self._state
