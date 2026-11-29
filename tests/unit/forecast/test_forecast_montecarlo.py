"""Tests for MonteCarloEngine (PLAN.md 5.9.8)."""

from __future__ import annotations

import itertools
import random

import pytest

from taskflow.core.forecast.montecarlo import MonteCarloEngine, MonteCarloResult
from taskflow.core.policies import fifo

# ---------------------------------------------------------------------------
# Minimal diamond DAG: A -> B, A -> C, B -> D, C -> D
# ---------------------------------------------------------------------------

CHILDREN = {"a": ["b", "c"], "b": ["d"], "c": ["d"], "d": []}
PARENTS = {"a": [], "b": ["a"], "c": ["a"], "d": ["b", "c"]}


def _engine(seed: int = 42, n_trials: int = 1000) -> MonteCarloEngine:
    return MonteCarloEngine(rng=random.Random(seed), n_trials=n_trials)


def _run(
    engine: MonteCarloEngine,
    task_durations: dict[str, float],
    *,
    deadline: float | None = None,
    finished_at: dict[str, float] | None = None,
    running_until: dict[str, float] | None = None,
) -> MonteCarloResult:
    task_samples = {t: [d] for t, d in task_durations.items()}
    return engine.run(
        CHILDREN,
        PARENTS,
        workers=4,
        finished_at=finished_at or {},
        running_until=running_until or {},
        task_samples=task_samples,
        run_history=[task_durations],
        priority=fifo,
        now=0.0,
        deadline=deadline,
    )


# ---------------------------------------------------------------------------
# Determinism with fixed seed
# ---------------------------------------------------------------------------


def test_deterministic_with_fixed_seed() -> None:
    # PLAN checklist: MC is deterministic when given the same rng seed.
    r1 = _run(_engine(seed=0), {"a": 1.0, "b": 2.0, "c": 3.0, "d": 4.0})
    r2 = _run(_engine(seed=0), {"a": 1.0, "b": 2.0, "c": 3.0, "d": 4.0})
    assert r1.p50_at == r2.p50_at
    assert r1.p90_at == r2.p90_at


# ---------------------------------------------------------------------------
# Zero-variance: same point as the deterministic simulator
# ---------------------------------------------------------------------------


def test_zero_variance_matches_simulator() -> None:
    # PLAN checklist: when every sample in every trial has the same duration,
    # all finish_times are identical, so p10 == p50 == p90 == simulator result.
    from taskflow.core.forecast.simulator import simulate

    durations = {"a": 1.0, "b": 2.0, "c": 3.0, "d": 4.0}
    task_samples = {t: [d] * 20 for t, d in durations.items()}
    # All 20 samples identical -> every trial picks the same duration.
    engine = MonteCarloEngine(rng=random.Random(42), n_trials=200)
    mc = engine.run(
        CHILDREN,
        PARENTS,
        workers=4,
        finished_at={},
        running_until={},
        task_samples=task_samples,
        run_history=[durations],
        priority=fifo,
        now=0.0,
    )
    sim = simulate(
        CHILDREN,
        PARENTS,
        workers=4,
        finished_at={},
        running_until={},
        duration=lambda t: durations[t],
        priority=fifo,
        now=0.0,
    )
    assert mc.p10_at == pytest.approx(sim.finish_at, abs=1e-9)
    assert mc.p50_at == pytest.approx(sim.finish_at, abs=1e-9)
    assert mc.p90_at == pytest.approx(sim.finish_at, abs=1e-9)


# ---------------------------------------------------------------------------
# Deadline probability monotonically increases with later deadlines
# ---------------------------------------------------------------------------


def test_deadline_probability_monotone() -> None:
    # PLAN checklist: P(finish <= deadline) is monotonically non-decreasing in deadline.
    durations = {"a": 1.0, "b": 2.0, "c": 3.0, "d": 4.0}
    task_samples = {t: [d * m for m in (0.5, 1.0, 1.5, 2.0)] for t, d in durations.items()}
    engine = MonteCarloEngine(rng=random.Random(7), n_trials=500)
    deadlines = [5.0, 7.0, 9.0, 12.0, 20.0, 50.0]
    probs = []
    for dl in deadlines:
        r = engine.run(
            CHILDREN,
            PARENTS,
            workers=4,
            finished_at={},
            running_until={},
            task_samples=task_samples,
            run_history=[durations],
            priority=fifo,
            now=0.0,
            deadline=dl,
        )
        assert r.deadline_probability is not None
        probs.append(r.deadline_probability)
    # Each probability must be >= the previous one.
    for prev, curr in itertools.pairwise(probs):
        assert curr >= prev


def test_no_deadline_probability_is_none() -> None:
    r = _run(_engine(), {"a": 1.0, "b": 2.0, "c": 3.0, "d": 4.0})
    assert r.deadline_probability is None


def test_impossible_deadline_probability_zero() -> None:
    # Deadline before "now" (now=0, deadline=-1).
    durations = {"a": 1.0, "b": 2.0, "c": 3.0, "d": 4.0}
    task_samples = {t: [d] for t, d in durations.items()}
    engine = _engine()
    r = engine.run(
        CHILDREN,
        PARENTS,
        workers=4,
        finished_at={},
        running_until={},
        task_samples=task_samples,
        run_history=[durations],
        priority=fifo,
        now=0.0,
        deadline=-1.0,
    )
    assert r.deadline_probability == pytest.approx(0.0)


def test_certain_deadline_probability_one() -> None:
    # Deadline far beyond any possible finish time.
    durations = {"a": 1.0, "b": 2.0, "c": 3.0, "d": 4.0}
    task_samples = {t: [d] for t, d in durations.items()}
    engine = _engine()
    r = engine.run(
        CHILDREN,
        PARENTS,
        workers=4,
        finished_at={},
        running_until={},
        task_samples=task_samples,
        run_history=[durations],
        priority=fifo,
        now=0.0,
        deadline=1_000_000.0,
    )
    assert r.deadline_probability == pytest.approx(1.0)


# ---------------------------------------------------------------------------
# Quantile ordering
# ---------------------------------------------------------------------------


def test_quantile_ordering() -> None:
    durations = {"a": 1.0, "b": 2.0, "c": 3.0, "d": 4.0}
    r = _run(_engine(), durations)
    assert r.p10_at <= r.p50_at <= r.p90_at


# ---------------------------------------------------------------------------
# Bootstrap-by-run preserves run data
# ---------------------------------------------------------------------------


def test_bootstrap_uses_run_history() -> None:
    # With a single run in history, every trial picks that same run; p50 == simulator result.
    durations = {"a": 1.0, "b": 2.0, "c": 3.0, "d": 4.0}
    r = _run(_engine(n_trials=200), durations)
    assert r.p50_at > 0.0


def test_empty_run_history_falls_back_to_task_samples() -> None:
    # No run history: must fall back to independent sampling from task_samples.
    durations = {"a": 1.0, "b": 2.0, "c": 3.0, "d": 4.0}
    task_samples = {t: [d] for t, d in durations.items()}
    engine = _engine(n_trials=200)
    r = engine.run(
        CHILDREN,
        PARENTS,
        workers=4,
        finished_at={},
        running_until={},
        task_samples=task_samples,
        run_history=[],  # empty
        priority=fifo,
        now=0.0,
    )
    assert r.p50_at > 0.0


# ---------------------------------------------------------------------------
# Running tasks: their remaining time is sampled given how long they have run
# ---------------------------------------------------------------------------

# Only "a" is left, and it is running: all the spread comes from sampling it.
SOLO_CHILDREN: dict[str, list[str]] = {"a": []}
SOLO_PARENTS: dict[str, list[str]] = {"a": []}
A_SAMPLES = [float(d) for d in range(1, 21)]  # 1..20 s


def _run_solo(
    *,
    elapsed: float | None,
    samples: list[float] = A_SAMPLES,
    history: list[dict[str, float]] | None = None,
    point_until: float = 100.0 + 7.0,
) -> MonteCarloResult:
    return _engine(n_trials=500).run(
        SOLO_CHILDREN,
        SOLO_PARENTS,
        workers=1,
        finished_at={},
        running_until={"a": point_until},
        task_samples={"a": samples},
        run_history=history or [],
        priority=fifo,
        now=100.0,
        running_elapsed=None if elapsed is None else {"a": elapsed},
    )


def test_a_running_task_is_sampled_from_its_tail() -> None:
    # Ran 10 s; history 1..20 s. Its whole duration is one of 11..20, so it ends
    # 1..10 s from now: spread, and never before "now + 1".
    r = _run_solo(elapsed=10.0)

    assert 100.0 + 1.0 <= r.p10_at < r.p50_at < r.p90_at <= 100.0 + 10.0


def test_without_elapsed_a_running_task_keeps_the_point_estimate() -> None:
    r = _run_solo(elapsed=None)

    assert r.p10_at == r.p50_at == r.p90_at == 107.0


def test_a_task_past_almost_all_its_history_keeps_the_point_estimate() -> None:
    # Ran 18.5 s: only 19 and 20 are longer, below min_tail (3). The history says
    # too little, so the point estimate (the "as much again" rule upstream) stays.
    r = _run_solo(elapsed=18.5)

    assert r.p10_at == r.p90_at == 107.0


def test_the_trials_past_run_supplies_the_duration_when_it_is_long_enough() -> None:
    # The only past run had "a" at 15 s > 10 s elapsed: every trial uses it (keeps the
    # run's correlation), so the finish is exactly 5 s from now.
    r = _run_solo(elapsed=10.0, history=[{"a": 15.0}])

    assert r.p10_at == r.p90_at == 105.0


def test_a_past_run_shorter_than_elapsed_falls_back_to_the_tail() -> None:
    r = _run_solo(elapsed=10.0, history=[{"a": 4.0}])

    assert 101.0 <= r.p10_at < r.p90_at <= 110.0
