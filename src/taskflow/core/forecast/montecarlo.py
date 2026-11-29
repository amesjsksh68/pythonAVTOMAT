"""Monte Carlo engine for probabilistic pipeline completion forecast (PLAN.md 5.9.8).

Bootstrap sampling by whole historical pipeline runs preserves cross-task
correlations (slow API, high server load, same noisy environment for every
task in a run) that per-task independent sampling would miss.

Quantiles of individual tasks MUST NOT be summed to get a pipeline quantile:
P(both tasks <= p90) = 0.81, not 0.9.  Running full simulations avoids this
mistake (PLAN.md 5.9.8).

``rng`` is injected so tests are deterministic with a fixed seed.
"""

from __future__ import annotations

import random
from collections.abc import Callable, Collection, Mapping, Sequence
from dataclasses import dataclass

from taskflow.core.forecast.simulator import simulate


@dataclass(frozen=True)
class MonteCarloResult:
    """Probabilistic forecast for a pipeline run.

    ``p10_at``, ``p50_at``, ``p90_at``: empirical quantiles of simulated finish times.
    ``deadline_probability``: fraction of trials that finished at or before ``deadline``
    (``None`` when no deadline was given).
    """

    p10_at: float
    p50_at: float
    p90_at: float
    deadline_probability: float | None


class MonteCarloEngine:
    """Probabilistic pipeline finish via bootstrap Monte Carlo.

    One trial: pick one random past complete run from ``run_history``, use
    each pending task's duration from that run if available, else draw
    independently from ``task_samples``.  Call the same ``simulate()`` as the
    deterministic forecast; record ``finish_at``.  Repeat ``n_trials`` times.

    Running tasks are sampled too when ``running_elapsed`` says how long each has
    run: its whole duration is drawn given that it is longer than ``elapsed``. The
    trial's past run supplies it if that run's duration is past ``elapsed`` (keeps
    the run's correlation), else a random duration from the task's tail (samples
    longer than ``elapsed``). Either way the draw follows the tail distribution.
    With fewer than ``min_tail`` such samples the history says too little (the
    task is about to outrun it, or has), and the trial keeps the point estimate
    from ``running_until``, exactly as the deterministic forecast does.

    Without this, the end of a run, when most of what is left is running tasks,
    had almost no spread: p90 covered ~60% of runs instead of 90% at 75% of the run
    (``benchmarks/forecast_scenarios.py``, scenario 6).
    """

    def __init__(self, rng: random.Random, n_trials: int = 1000, min_tail: int = 3) -> None:
        self._rng = rng
        self._n_trials = n_trials
        self._min_tail = min_tail

    def run(
        self,
        children: Mapping[str, Collection[str]],
        parents: Mapping[str, Collection[str]],
        workers: int,
        finished_at: Mapping[str, float],
        running_until: Mapping[str, float],
        task_samples: Mapping[str, Sequence[float]],
        run_history: Sequence[Mapping[str, float]],
        priority: Callable[[str, int], float],
        now: float,
        *,
        deadline: float | None = None,
        running_elapsed: Mapping[str, float] | None = None,
    ) -> MonteCarloResult:
        """Run ``n_trials`` simulations and return empirical quantiles.

        ``task_samples``: per-task sliding window of durations (independent fallback),
        for pending tasks and, to sample them, running ones.
        ``run_history``: list of dicts {task_id: duration} from past complete runs
        (bootstrap source for correlated sampling).
        ``running_elapsed``: seconds each running task has run; ``None`` keeps every
        running task at its ``running_until``.
        """
        pending = {v for v in children if v not in finished_at and v not in running_until}
        tails = self._tails(running_until, running_elapsed or {}, task_samples)

        finish_times: list[float] = []
        for _ in range(self._n_trials):
            run: Mapping[str, float] = self._rng.choice(run_history) if run_history else {}
            sampled = self._sample_durations(pending, task_samples, run)
            trial_until = dict(running_until)
            for t, (elapsed, tail) in tails.items():
                d = run.get(t)
                if d is None or d <= elapsed:
                    d = self._rng.choice(tail)
                trial_until[t] = now + d - elapsed
            # Capture sampled in a default arg to close over the dict correctly.
            result = simulate(
                children,
                parents,
                workers,
                finished_at=finished_at,
                running_until=trial_until,
                duration=(lambda t, _d=sampled: _d.get(t, 0.0)),  # type: ignore[misc]
                priority=priority,
                now=now,
            )
            finish_times.append(result.finish_at)

        finish_times.sort()
        p10 = _quantile(finish_times, 0.1)
        p50 = _quantile(finish_times, 0.5)
        p90 = _quantile(finish_times, 0.9)
        deadline_prob: float | None = None
        if deadline is not None:
            deadline_prob = sum(1 for t in finish_times if t <= deadline) / len(finish_times)
        return MonteCarloResult(
            p10_at=p10, p50_at=p50, p90_at=p90, deadline_probability=deadline_prob
        )

    def _tails(
        self,
        running_until: Mapping[str, float],
        running_elapsed: Mapping[str, float],
        task_samples: Mapping[str, Sequence[float]],
    ) -> dict[str, tuple[float, list[float]]]:
        """Running tasks to sample: task -> (elapsed, samples longer than elapsed).

        Only tasks with at least ``min_tail`` such samples; the rest keep their
        ``running_until``. Computed once per ``run``, not per trial.
        """
        tails: dict[str, tuple[float, list[float]]] = {}
        for t in running_until:
            elapsed = running_elapsed.get(t)
            if elapsed is None:
                continue
            tail = [d for d in task_samples.get(t, ()) if d > elapsed]
            if len(tail) >= self._min_tail:
                tails[t] = (elapsed, tail)
        return tails

    def _sample_durations(
        self,
        pending: set[str],
        task_samples: Mapping[str, Sequence[float]],
        run: Mapping[str, float],
    ) -> dict[str, float]:
        """Sample durations for pending tasks (one trial).

        Bootstrap: ``run`` is the trial's random past run; for each task use that
        run's duration if present, else draw independently from ``task_samples``.
        Falls back to 0.0 when no data is available at all (should not happen
        in a warmed-up estimator).
        """
        result: dict[str, float] = {}
        for t in pending:
            if t in run:
                result[t] = run[t]
            else:
                samples = task_samples.get(t)
                if samples:
                    result[t] = self._rng.choice(list(samples))
                else:
                    result[t] = 0.0
        return result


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
