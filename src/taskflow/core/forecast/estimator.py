"""Duration estimation: sliding statistics per task and strategy selection.

The DurationStats window (maxlen 50) stores the most recent successful run
durations.  Three strategies read from it differently: median is robust to
outliers, ewma weights recent runs more, p90 sizes for the slow case.

Fallback chain (PLAN.md 5.9.1):
  task_history  (≥ MIN_HISTORY samples)
    → handler_history (pool tasks with the same handler, ≥ MIN_HISTORY total)
    → timeout_fallback (timeout / 2)

``confidence`` is a heuristic label, not a probability (PLAN.md 5.9.1):
  low      < MIN_HISTORY samples or fallback
  moderate IQR / median > MODERATE_IQR_RATIO  (high spread relative to centre)
  high     otherwise

IQR (interquartile range = Q3 - Q1) is used instead of the coefficient of
variation because it is resistant to the extreme outliers that break CV.
"""

from __future__ import annotations

from collections import deque
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Literal

WINDOW_SIZE = 50
MIN_HISTORY = 5
MODERATE_IQR_RATIO = 0.5


@dataclass
class DurationStats:
    """Sliding window of successful run durations for one task.

    ``add`` is O(1); ``median``/``quantile`` sort on demand — fast for 50 values.
    ``ewma`` tracks an exponentially weighted moving average with ``alpha``.
    """

    window: deque[float] = field(default_factory=lambda: deque(maxlen=WINDOW_SIZE))
    ewma: float | None = None
    alpha: float = 0.3

    def add(self, d: float) -> None:
        self.window.append(d)
        self.ewma = d if self.ewma is None else self.alpha * d + (1 - self.alpha) * self.ewma

    def median(self) -> float:
        return _quantile(sorted(self.window), 0.5)

    def quantile(self, q: float) -> float:
        """Linear-interpolation quantile (Type 7). O(n log n) for n ≤ 50."""
        return _quantile(sorted(self.window), q)

    def samples(self) -> Sequence[float]:
        """A snapshot of the window for bootstrap sampling (Monté-Carlo, stage 5b)."""
        return list(self.window)

    def recency_weights(self) -> list[float]:
        """EWMA weights of the window, oldest first: ``(1 - alpha) ** age``.

        The same decay as ``ewma``, so a weighted statistic over the window follows a
        regime change as fast as the ewma estimate does. Not normalised.
        """
        n = len(self.window)
        return [(1 - self.alpha) ** (n - 1 - i) for i in range(n)]


@dataclass(frozen=True)
class DurationEstimate:
    """Point estimate of a task's duration with metadata.

    ``confidence`` is a heuristic label (not a probability) based on how stable
    the history is.  ``source`` says which fallback level produced it.
    """

    duration: float
    sample_count: int
    confidence: Literal["high", "moderate", "low"]
    source: Literal["task_history", "handler_history", "timeout_fallback"]


class DurationEstimator:
    """Estimates task durations from their run history.

    One estimator is shared across all three strategies; call
    ``estimate(task_id, strategy=...)`` to override the default for snapshot
    comparisons without maintaining three separate instances.
    """

    def __init__(
        self,
        default_strategy: Literal["median", "ewma", "p90"] = "median",
        *,
        alpha: float = 0.3,
    ) -> None:
        self._strategy = default_strategy
        self._alpha = alpha
        self._stats: dict[str, DurationStats] = {}
        self._handler_of: dict[str, str] = {}
        self._timeout_of: dict[str, float] = {}

    @property
    def strategy(self) -> Literal["median", "ewma", "p90"]:
        """The default strategy, used when ``estimate`` gets none."""
        return self._strategy

    def register_task(self, task_id: str, handler: str, timeout: float) -> None:
        """Record task metadata (idempotent, called at registration and warm-up)."""
        self._handler_of[task_id] = handler
        self._timeout_of[task_id] = timeout
        if task_id not in self._stats:
            self._stats[task_id] = DurationStats(alpha=self._alpha)

    def add_duration(self, task_id: str, duration: float) -> None:
        """Record one successful run duration.

        Only SUCCESS durations should be passed here; failed and skipped runs
        do not reflect normal operation (PLAN.md 5.9.1).
        """
        if task_id not in self._stats:
            self._stats[task_id] = DurationStats(alpha=self._alpha)
        self._stats[task_id].add(duration)

    def get_stats(self, task_id: str) -> DurationStats | None:
        """Raw stats for a task; ``None`` if no history and not registered."""
        return self._stats.get(task_id)

    def estimate(
        self,
        task_id: str,
        strategy: Literal["median", "ewma", "p90"] | None = None,
    ) -> DurationEstimate:
        """Estimate the duration of ``task_id`` using ``strategy`` (or the default)."""
        strat = strategy or self._strategy
        stats = self._stats.get(task_id)
        if stats and len(stats.window) >= MIN_HISTORY:
            return _make_estimate(stats, strat, "task_history")

        handler = self._handler_of.get(task_id)
        if handler:
            pool = self._pool_handler(handler, exclude=task_id)
            if pool is not None and len(pool.window) >= MIN_HISTORY:
                return _make_estimate(pool, strat, "handler_history")

        timeout = self._timeout_of.get(task_id, 60.0)
        return DurationEstimate(
            duration=timeout / 2,
            sample_count=0,
            confidence="low",
            source="timeout_fallback",
        )

    def _pool_handler(self, handler: str, exclude: str) -> DurationStats | None:
        """Combine durations from all tasks with the same handler (excluding ``exclude``)."""
        pool = DurationStats(alpha=self._alpha)
        for task_id, stats in self._stats.items():
            if task_id != exclude and self._handler_of.get(task_id) == handler:
                for d in stats.window:
                    pool.add(d)
        return pool if pool.window else None


# -- helpers --------------------------------------------------------------------------


def _make_estimate(
    stats: DurationStats,
    strategy: Literal["median", "ewma", "p90"],
    source: Literal["task_history", "handler_history"],
) -> DurationEstimate:
    if strategy == "ewma":
        duration = stats.ewma if stats.ewma is not None else stats.median()
    elif strategy == "p90":
        duration = stats.quantile(0.9)
    else:
        duration = stats.median()
    return DurationEstimate(
        duration=duration,
        sample_count=len(stats.window),
        confidence=_confidence(stats),
        source=source,
    )


def _confidence(stats: DurationStats) -> Literal["high", "moderate", "low"]:
    n = len(stats.window)
    if n < MIN_HISTORY:
        return "low"
    q1 = stats.quantile(0.25)
    q3 = stats.quantile(0.75)
    median = stats.median()
    if median <= 0:
        return "low"
    iqr = q3 - q1
    if iqr / median > MODERATE_IQR_RATIO:
        return "moderate"
    return "high"


def _quantile(sorted_values: list[float], q: float) -> float:
    """Linear interpolation quantile (Type 7 method). O(1) for a pre-sorted list."""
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
