"""benchmarks/forecast_scenarios.py: the harness measures what it claims.

The key check is the noiseless case: with every run identical, the forecast must be
exact, so any error the benchmark reports comes from the noise, not the harness.
"""

from __future__ import annotations

import random

import pytest
from benchmarks.forecast_scenarios import (
    CHAIN,
    HANG_SLACKS,
    WIDE,
    Bench,
    Noise,
    Pipeline,
    accuracy_runs,
    bench_hang,
    brier,
    calibration_error,
    detection_minutes,
    false_alarm_share,
    first_crossing,
    hang_runs,
    mc_runs,
    recovered_at,
    run_all,
    trailing_mean,
)

EXACT = 1e-9


# -- noise model ----------------------------------------------------------------------


def test_no_noise_gives_the_base_durations() -> None:
    assert Noise().sample(CHAIN.base, random.Random(1)) == CHAIN.base


def test_outliers_and_slow_mode_multiply() -> None:
    rng = random.Random(1)
    assert Noise(outlier_p=1.0).sample(CHAIN.base, rng) == {t: 5 * d for t, d in CHAIN.base.items()}
    assert Noise(slow_mode_p=1.0, slow_mode_factor=3).sample(CHAIN.base, rng, scale=2) == {
        t: 6 * d for t, d in CHAIN.base.items()
    }


# -- accuracy harness -----------------------------------------------------------------


@pytest.mark.parametrize(("pipeline", "workers"), [(CHAIN, 2), (WIDE, 2), (WIDE, 6)])
async def test_noiseless_runs_are_forecast_exactly(pipeline: Pipeline, workers: int) -> None:
    results = await accuracy_runs(pipeline, workers, Noise(), 3, random.Random(1))

    for r in results:
        assert len(r.probes) == 3
        assert all(abs(r.rel_error(p)) < EXACT for p in r.probes)


async def test_cpm_is_optimistic_on_a_graph_wider_than_the_slots() -> None:
    # Six parallel tasks, two slots: the critical path alone ignores the queueing.
    results = await accuracy_runs(WIDE, 2, Noise(), 3, random.Random(1))

    assert all(r.rel_error(r.probes[0], cpm=True) < -0.1 for r in results)


async def test_events_follow_the_dispatcher_schedule() -> None:
    bench = Bench(CHAIN, 2)
    r = await bench.run(dict(CHAIN.base))

    assert r.finish - r.start == sum(CHAIN.base.values())
    # One forecast after each success; the last one is the actual finish.
    assert len(r.after_success) == 4
    assert r.after_success[-1] == (r.finish - r.start, r.finish)


# -- hang -----------------------------------------------------------------------------


def test_first_crossing() -> None:
    points = [(60.0, 900.0), (120.0, 1100.0), (180.0, 1300.0)]
    assert first_crossing(points, 1000.0) == 120.0
    assert first_crossing(points, 2000.0) is None


async def test_recheck_alerts_in_time_and_events_alone_do_not() -> None:
    rows = bench_hang(await hang_runs(3))

    assert [r.slack for r in rows] == list(HANG_SLACKS)
    for r in rows:
        assert r.recheck_in_time == 1.0
        assert r.recheck_lead > 0
        assert r.events_in_time == 0.0
        assert r.events_lead < 0
    # More slack, more warning.
    assert rows[0].recheck_lead < rows[-1].recheck_lead


# -- overrun --------------------------------------------------------------------------


async def test_noiseless_runs_raise_no_false_overrun() -> None:
    assert await false_alarm_share(Noise(), 2.0, 5, random.Random(1)) == 0.0


@pytest.mark.parametrize(("factor", "minutes"), [(3.0, 9.0), (5.0, 15.0)])
async def test_noiseless_hang_is_reported_at_factor_times_the_median(
    factor: float, minutes: float
) -> None:
    # tb always took 180 s: [SLOW] at factor x 180 s into the hang, on a minute check.
    assert await detection_minutes(factor, 2, 0, noise=Noise()) == minutes


# -- shift ----------------------------------------------------------------------------


def test_recovered_at_needs_the_error_to_stay_low() -> None:
    assert recovered_at([0.9, 0.1, 0.5, 0.1, 0.1], 0.2) == 4
    assert recovered_at([0.1, 0.1], 0.2) == 1
    assert recovered_at([0.1, 0.9], 0.2) is None


def test_trailing_mean() -> None:
    assert trailing_mean([3.0, 1.0, 2.0, 6.0], 3) == [3.0, 2.0, 2.0, 3.0]


# -- Monte Carlo ----------------------------------------------------------------------


async def test_noiseless_monte_carlo_is_exact_and_sure() -> None:
    # Every run identical: all trials agree, so p50 = p90 = the actual finish, and the
    # probability of a deadline past the makespan is 1.
    makespan = sum(CHAIN.base.values())
    results = await mc_runs(CHAIN, 2, Noise(), 3, "t", mc_trials=20, deadline_after=makespan + 1)

    for r in results:
        for p in r.probes:
            assert p.p50_at is not None
            assert p.p90_at is not None
            assert abs(p.p50_at - r.finish) < EXACT
            assert abs(p.p90_at - r.finish) < EXACT
            assert p.deadline_probability == 1.0


async def test_without_monte_carlo_the_fields_stay_empty() -> None:
    results = await mc_runs(CHAIN, 2, Noise(), 1, "t", mc_trials=None, deadline_after=1.0)

    assert all(p.p50_at is None and p.deadline_probability is None for p in results[0].probes)


def test_calibration_error() -> None:
    # "80 %" that comes true 4 times out of 5 is calibrated; "100 %" never true is not.
    assert calibration_error([(0.8, True)] * 4 + [(0.8, False)]) == pytest.approx(0.0)
    assert calibration_error([(1.0, False)] * 3) == 1.0
    # Half the forecasts off by 0.5, half exact: 0.25 overall.
    assert calibration_error([(0.5, True), (0.5, True), (0.0, False), (0.0, False)]) == 0.25


def test_brier() -> None:
    assert brier([(1.0, True), (0.0, False)]) == 0.0
    assert brier([(0.5, True), (0.5, False)]) == 0.25
    assert brier([(1.0, False)]) == 1.0


# -- end to end -----------------------------------------------------------------------


async def test_run_all_prints_seven_tables() -> None:
    lines: list[str] = []

    await run_all(3, out=lines.append, mc_trials=20)

    text = "\n".join(lines)
    for heading in ("1. Noise", "2. Shape", "3. Shift", "4. Hang", "5. [SLOW]", "6. Monte Carlo"):
        assert heading in text
    assert sum(line.startswith("|---") for line in text.splitlines()) == 7  # table rules
