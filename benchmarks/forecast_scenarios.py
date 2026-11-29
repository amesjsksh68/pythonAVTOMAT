"""Forecast accuracy scenarios on simulated time.

``forecast_accuracy.py`` runs the real service with real ``sleep``: honest end to end,
but one configuration takes ~9 minutes and the numbers drift between runs. Here the
``Forecaster`` gets the same events (RunStarted / RunSucceeded / PipelineFinished) on
a manual clock, so hundreds of runs of an hour-long pipeline take seconds, and a fixed
seed gives the same table every time.

What "reality" is: a run's actual durations are drawn from a noise model, and the
start/finish moments come from ``simulate`` with those *actual* durations and the same
``fifo`` policy. The simulator replays the dispatcher (same priority, same slot
refill order), so the events arrive in the order the service would publish them.
What this does not cover: dispatcher latency, retries, failures, concurrent runs.

Error is relative: ``(forecast - actual finish) / (actual finish - now)``, i.e. a share
of the time that was really left. Units then do not matter: the forecast is
scale-free, so a 9-second and a 9-hour pipeline with the same relative noise give the
same table. Forecasts are taken at 25 / 50 / 75 % of the run's *time* (``recheck``),
so they often land in the middle of a task and exercise the remaining-time estimates.

Scenarios:

1. noise      — relative jitter x share of 5x outliers, plus a two-mode pipeline.
2. shape      — chain vs a graph wider than the worker slots: simulation vs CPM.
3. shift      — every task becomes 3x slower for good: how many runs until each
                strategy catches up.
4. hang       — one task hangs for an hour: how long before the deadline the SLA
                alert comes, with and without the periodic re-check.
5. overrun    — the [SLOW] alert: false alarms on ordinary noisy runs and the time
                to report a real hang, per ``overrun_factor``.
6. montecarlo — whether the Monte Carlo p50 / p90 and deadline probability are
                calibrated and worth their cost next to the point forecast.

Usage::

    uv run python -m benchmarks.forecast_scenarios            # ~2.5 min, 2 of them Monte Carlo
    uv run python -m benchmarks.forecast_scenarios --quick    # smoke run, seconds
"""

from __future__ import annotations

import argparse
import asyncio
import random
import statistics
import sys
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal

# Allow ``python -m benchmarks.forecast_scenarios`` from the repo root.
sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from taskflow.core.dag import Dag
from taskflow.core.events import (
    EventBus,
    PipelineFinished,
    RunStarted,
    RunSucceeded,
    TaskOverrun,
)
from taskflow.core.forecast.estimator import DurationEstimator
from taskflow.core.forecast.forecaster import Forecaster
from taskflow.core.forecast.montecarlo import MonteCarloEngine
from taskflow.core.forecast.simulator import simulate
from taskflow.core.policies import fifo
from taskflow.core.registry import PipelineSpec
from taskflow.handlers import builtin  # noqa: F401  (registers "sleep")
from taskflow.handlers.registry import HANDLERS, validation_context
from taskflow.models import RunStatus, TaskDefinition
from taskflow.storage.memory import InMemoryRunRepository

Strategy = Literal["median", "ewma", "p90"]

PROBE_FRACTIONS = (0.25, 0.5, 0.75)
WARMUP_RUNS = 20
GAP_BETWEEN_RUNS = 3600.0
HANG_SEC = 3600.0
HANG_TIMEOUT = 7200.0
RECHECK_SEC = 60.0
DEFAULT_RUNS = 200


# ---------------------------------------------------------------------------
# Pipelines and noise
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class Pipeline:
    name: str
    spec: PipelineSpec
    base: dict[str, float]
    """Typical duration of each task, seconds."""

    @property
    def total_base(self) -> float:
        return sum(self.base.values())


def make_pipeline(
    name: str, tasks: Sequence[tuple[str, Sequence[str], float]], timeout: float = HANG_TIMEOUT
) -> Pipeline:
    ctx = validation_context(HANDLERS)
    definitions: dict[str, TaskDefinition] = {}
    for task_id, deps, _ in tasks:
        definitions[task_id] = TaskDefinition.model_validate(
            {
                "id": task_id,
                "handler": "sleep",
                "params": {"seconds": 0},
                "depends_on": list(deps),
                "timeout": timeout,
                **({"schedule": {"kind": "interval", "value": "86400"}} if not deps else {}),
            },
            context=ctx,
        )
    root = next(t for t, deps, _ in tasks if not deps)
    spec = PipelineSpec(
        root=root,
        tasks=definitions,
        dag=Dag.from_dependencies({t: d.depends_on for t, d in definitions.items()}),
    )
    return Pipeline(name, spec, {t: sec for t, _, sec in tasks})


# A chain: on it the worker limit never matters, CPM and simulation coincide.
CHAIN = make_pipeline(
    "chain",
    [("ta", [], 120.0), ("tb", ["ta"], 180.0), ("tc", ["tb"], 90.0), ("td", ["tc"], 150.0)],
)
# Six parallel tasks between a root and a join: wider than 2-3 worker slots.
WIDE = make_pipeline(
    "wide",
    [
        ("root", [], 30.0),
        *[
            (f"p{i}", ["root"], sec)
            for i, sec in enumerate((60.0, 90.0, 120.0, 150.0, 60.0, 90.0), start=1)
        ],
        ("join", [f"p{i}" for i in range(1, 7)], 30.0),
    ],
)


@dataclass(frozen=True)
class Noise:
    """Same model as the ``sleep`` handler, plus an optional per-run slow mode.

    Each task: ``base * U(1 - jitter, 1 + jitter)``, and with ``outlier_p`` that run
    of the task is ``outlier_factor`` times longer. With ``slow_mode_p`` the whole
    run (every task) is ``slow_mode_factor`` times longer: "there was data today".
    """

    jitter: float = 0.0
    outlier_p: float = 0.0
    outlier_factor: float = 5.0
    slow_mode_p: float = 0.0
    slow_mode_factor: float = 5.0

    def sample(
        self, base: dict[str, float], rng: random.Random, scale: float = 1.0
    ) -> dict[str, float]:
        mode = self.slow_mode_factor if rng.random() < self.slow_mode_p else 1.0
        durations = {}
        for task_id, sec in base.items():
            d = sec * scale * mode * rng.uniform(1 - self.jitter, 1 + self.jitter)
            if rng.random() < self.outlier_p:
                d *= self.outlier_factor
            durations[task_id] = d
        return durations


MODERATE = Noise(jitter=0.2, outlier_p=0.05)


# ---------------------------------------------------------------------------
# The harness: one forecaster, runs fed to it as events on a manual clock
# ---------------------------------------------------------------------------


class ManualClock:
    """Both scales are the same number; time moves only when the harness sets it."""

    def __init__(self) -> None:
        self.t = 0.0

    def now(self) -> float:
        return self.t

    def wall(self) -> float:
        return self.t

    async def sleep_until(self, t: float, wakeup: asyncio.Event) -> bool:
        raise NotImplementedError("the harness calls Forecaster.recheck() itself")


@dataclass(frozen=True)
class Probe:
    at: float
    """Seconds since the run started."""
    finish_at: float
    """Simulation forecast (the service's ``finish_at``), absolute."""
    cpm_finish_at: float
    p50_at: float | None = None
    p90_at: float | None = None
    deadline_probability: float | None = None
    """Monte Carlo fields: ``None`` unless the bench has ``mc_trials``."""
    seconds: float = 0.0
    """Wall-clock time the re-check took: the cost of one forecast."""


@dataclass
class RunResult:
    start: float
    finish: float
    probes: list[Probe] = field(default_factory=list)
    after_success: list[tuple[float, float]] = field(default_factory=list)
    """(seconds since start, forecast) right after each RunSucceeded: what the SLA
    check saw before the periodic re-check existed."""
    overruns: list[float] = field(default_factory=list)
    """Seconds since start at which a TaskOverrun was published."""

    def rel_error(self, probe: Probe, *, cpm: bool = False) -> float:
        now = self.start + probe.at
        predicted = probe.cpm_finish_at if cpm else probe.finish_at
        return (predicted - self.finish) / (self.finish - now)


class Bench:
    def __init__(
        self,
        pipeline: Pipeline,
        workers: int,
        *,
        strategy: Strategy = "median",
        overrun_factor: float = 3.0,
        mc_trials: int | None = None,
        mc_seed: str = "mc",
        deadline_after: float | None = None,
    ) -> None:
        self.pipeline = pipeline
        self.workers = workers
        self.clock = ManualClock()
        self.bus = EventBus()
        self.deadline_after = deadline_after
        self._run_start = 0.0
        mc_engine = (
            None
            if mc_trials is None
            else MonteCarloEngine(rng=random.Random(mc_seed), n_trials=mc_trials)
        )
        self.forecaster = Forecaster(
            estimator=DurationEstimator(default_strategy=strategy),
            repo=InMemoryRunRepository(),
            clock=self.clock,
            workers=workers,
            priority=fifo,
            get_pipeline_spec=lambda run_id: pipeline.spec,
            get_pipeline_deadline=self._deadline,
            overrun_factor=overrun_factor,
            mc_engine=mc_engine,
        )
        self.forecaster.subscribe(self.bus)
        self.bus.subscribe(TaskOverrun, self._on_overrun)
        self._run_id = 0
        self._task_run_id = 0
        self._current: RunResult | None = None

    def _deadline(self, run_id: int) -> float | None:
        if self.deadline_after is None:
            return None
        return self._run_start + self.deadline_after

    def _on_overrun(self, event: TaskOverrun) -> None:
        if self._current is not None:
            self._current.overruns.append(self.clock.t - self._current.start)

    async def run(self, durations: dict[str, float], probe_at: Sequence[float] = ()) -> RunResult:
        """Feed one run to the forecaster; ``recheck`` at each offset in ``probe_at``."""
        self._run_id += 1
        run_id = self._run_id
        start = self.clock.t
        self._run_start = start
        schedule = simulate(
            self.pipeline.spec.dag.children,
            self.pipeline.spec.dag.parents,
            self.workers,
            finished_at={},
            running_until={},
            duration=durations.__getitem__,
            priority=fifo,
            now=start,
        )
        result = RunResult(start=start, finish=schedule.finish_at)
        self._current = result

        # (time, order, kind, task): a success before a start at the same moment, as
        # the dispatcher does; probes last. Times are rounded for ordering only:
        # finish - duration may differ from the parent's finish in the last bit.
        timeline: list[tuple[float, int, str, str]] = []
        for task_id, finish in schedule.finish_times.items():
            timeline.append((finish, 0, "succeed", task_id))
            timeline.append((finish - durations[task_id], 1, "start", task_id))
        timeline.extend((start + off, 2, "probe", "") for off in probe_at)
        timeline.sort(key=lambda e: (round(e[0], 6), e[1]))

        started: dict[str, float] = {}
        for t, _, kind, task_id in timeline:
            self.clock.t = max(self.clock.t, t)
            if kind == "start":
                started[task_id] = self.clock.t
                await self.bus.publish(
                    RunStarted(
                        run_id=self._next_task_run(),
                        pipeline_run_id=run_id,
                        task_id=task_id,
                        attempt=1,
                        started_at=self.clock.t,
                    )
                )
            elif kind == "succeed":
                await self.bus.publish(
                    RunSucceeded(
                        run_id=self._next_task_run(),
                        pipeline_run_id=run_id,
                        task_id=task_id,
                        attempt=1,
                        started_at=started[task_id],
                        finished_at=self.clock.t,
                        duration=durations[task_id],
                    )
                )
                forecast = self.forecaster.get_forecast(run_id)
                if forecast is not None:
                    result.after_success.append((self.clock.t - start, forecast.finish_at))
            else:
                t0 = time.perf_counter()
                await self.forecaster.recheck()
                seconds = time.perf_counter() - t0
                forecast = self.forecaster.get_forecast(run_id)
                if forecast is not None:
                    result.probes.append(
                        Probe(
                            self.clock.t - start,
                            forecast.finish_at,
                            forecast.cpm_finish_at,
                            forecast.p50_at,
                            forecast.p90_at,
                            forecast.deadline_probability,
                            seconds,
                        )
                    )

        await self.bus.publish(
            PipelineFinished(
                pipeline_run_id=run_id,
                root_task=self.pipeline.spec.root,
                status=RunStatus.SUCCESS,
                finished_at=self.clock.t,
            )
        )
        self._current = None
        self.clock.t += GAP_BETWEEN_RUNS
        return result

    def _next_task_run(self) -> int:
        self._task_run_id += 1
        return self._task_run_id

    async def warm_up(self, noise: Noise, rng: random.Random, runs: int = WARMUP_RUNS) -> None:
        for _ in range(runs):
            await self.run(noise.sample(self.pipeline.base, rng))


def probes_at_fractions(
    pipeline: Pipeline, durations: dict[str, float], workers: int
) -> list[float]:
    makespan = simulate(
        pipeline.spec.dag.children,
        pipeline.spec.dag.parents,
        workers,
        finished_at={},
        running_until={},
        duration=durations.__getitem__,
        priority=fifo,
        now=0.0,
    ).finish_at
    return [f * makespan for f in PROBE_FRACTIONS]


async def accuracy_runs(
    pipeline: Pipeline,
    workers: int,
    noise: Noise,
    runs: int,
    rng: random.Random,
    *,
    strategy: Strategy = "median",
) -> list[RunResult]:
    """Warm up, then ``runs`` measured runs probed at 25 / 50 / 75 % of their time."""
    bench = Bench(pipeline, workers, strategy=strategy)
    await bench.warm_up(noise, rng)
    results = []
    for _ in range(runs):
        durations = noise.sample(pipeline.base, rng)
        results.append(
            await bench.run(durations, probes_at_fractions(pipeline, durations, workers))
        )
    return results


def mean_abs(values: Sequence[float]) -> float:
    return statistics.fmean(abs(v) for v in values)


def p90_abs(values: Sequence[float]) -> float:
    return statistics.quantiles([abs(v) for v in values], n=10)[-1]


def pct(x: float) -> str:
    return f"{x * 100:.0f}%"


# ---------------------------------------------------------------------------
# 1. Noise
# ---------------------------------------------------------------------------

NOISE_ROWS: list[tuple[str, Noise]] = [
    ("jitter 5%", Noise(0.05)),
    ("jitter 5%, outliers 5%", Noise(0.05, 0.05)),
    ("jitter 20%", Noise(0.2)),
    ("jitter 20%, outliers 5%", Noise(0.2, 0.05)),
    ("jitter 20%, outliers 15%", Noise(0.2, 0.15)),
    ("jitter 50%", Noise(0.5)),
    ("jitter 50%, outliers 5%", Noise(0.5, 0.05)),
    ("jitter 50%, outliers 15%", Noise(0.5, 0.15)),
    ("two modes: half the runs 5x", Noise(0.2, slow_mode_p=0.5)),
]


@dataclass(frozen=True)
class NoiseRow:
    label: str
    mean_abs: tuple[float, ...]
    """Mean |relative error| at each of PROBE_FRACTIONS."""
    p90_abs_mid: float
    bias_mid: float


async def bench_noise(runs: int, seed: int = 0) -> list[NoiseRow]:
    rows = []
    for label, noise in NOISE_ROWS:
        rng = random.Random(f"noise-{label}-{seed}")
        results = await accuracy_runs(WIDE, 2, noise, runs, rng)
        per_probe = [[r.rel_error(r.probes[i]) for r in results] for i in range(3)]
        rows.append(
            NoiseRow(
                label,
                tuple(mean_abs(errs) for errs in per_probe),
                p90_abs(per_probe[1]),
                statistics.fmean(per_probe[1]),
            )
        )
    return rows


def noise_table(rows: list[NoiseRow]) -> str:
    lines = [
        "| task noise | 25% | 50% | 75% | p90 at 50% | bias at 50% |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for r in rows:
        a, b, c = (pct(x) for x in r.mean_abs)
        lines.append(f"| {r.label} | {a} | {b} | {c} | {pct(r.p90_abs_mid)} | {r.bias_mid:+.0%} |")
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# 2. Shape: simulation vs CPM
# ---------------------------------------------------------------------------

SHAPE_ROWS: list[tuple[Pipeline, int]] = [(CHAIN, 2), (WIDE, 2), (WIDE, 3), (WIDE, 6)]


@dataclass(frozen=True)
class ShapeRow:
    pipeline: str
    workers: int
    sim_abs: float
    cpm_abs: float
    sim_bias: float
    cpm_bias: float


async def bench_shape(runs: int, seed: int = 0) -> list[ShapeRow]:
    rows = []
    for pipeline, workers in SHAPE_ROWS:
        rng = random.Random(f"shape-{pipeline.name}-{workers}-{seed}")
        results = await accuracy_runs(pipeline, workers, MODERATE, runs, rng)
        sim = [r.rel_error(r.probes[0]) for r in results]
        cpm = [r.rel_error(r.probes[0], cpm=True) for r in results]
        rows.append(
            ShapeRow(
                pipeline.name,
                workers,
                mean_abs(sim),
                mean_abs(cpm),
                statistics.fmean(sim),
                statistics.fmean(cpm),
            )
        )
    return rows


def shape_table(rows: list[ShapeRow]) -> str:
    lines = [
        "| graph | workers | simulation abs | CPM abs | simulation bias | CPM bias |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for r in rows:
        lines.append(
            f"| {r.pipeline} | {r.workers} | {pct(r.sim_abs)} | {pct(r.cpm_abs)} "
            f"| {r.sim_bias:+.0%} | {r.cpm_bias:+.0%} |"
        )
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# 3. Regime shift
# ---------------------------------------------------------------------------

SHIFT_FACTOR = 3.0
SHIFT_NOISE = Noise(0.2)
SHIFT_BEFORE = 50  # a full estimator window of the old regime
SHIFT_AFTER = 60
SHIFT_REPORT = (1, 5, 10, 20, 30, 40, 60)
RECOVERY_WINDOW = 5
STRATEGIES: tuple[Strategy, ...] = ("median", "ewma", "p90")


@dataclass(frozen=True)
class ShiftRow:
    strategy: Strategy
    before: float
    after: tuple[float, ...]
    """Mean |error| at 25 % of the run, for the n-th run after the shift (1-based)."""
    recovered_at: int | None
    """First run from which the error, averaged over 5 runs, stays within 1.5x the
    pre-shift level. Averaged because single runs over a few repetitions are noisy."""


async def bench_shift(reps: int, seed: int = 0) -> list[ShiftRow]:
    rows = []
    for strategy in STRATEGIES:
        before: list[float] = []
        after: list[list[float]] = [[] for _ in range(SHIFT_AFTER)]
        for rep in range(reps):
            # Same seed for every strategy: they are compared on the very same runs.
            rng = random.Random(f"shift-{rep}-{seed}")
            bench = Bench(WIDE, 2, strategy=strategy)
            for i in range(SHIFT_BEFORE + SHIFT_AFTER):
                scale = 1.0 if i < SHIFT_BEFORE else SHIFT_FACTOR
                durations = SHIFT_NOISE.sample(WIDE.base, rng, scale)
                r = await bench.run(durations, probes_at_fractions(WIDE, durations, 2)[:1])
                err = abs(r.rel_error(r.probes[0]))
                if WARMUP_RUNS <= i < SHIFT_BEFORE:
                    before.append(err)
                elif i >= SHIFT_BEFORE:
                    after[i - SHIFT_BEFORE].append(err)
        base = statistics.fmean(before)
        means = [statistics.fmean(errs) for errs in after]
        rows.append(
            ShiftRow(
                strategy,
                base,
                tuple(means[n - 1] for n in SHIFT_REPORT),
                recovered_at(trailing_mean(means, RECOVERY_WINDOW), 1.5 * base),
            )
        )
    return rows


def trailing_mean(values: Sequence[float], window: int) -> list[float]:
    """Mean of each value and up to ``window - 1`` values before it."""
    return [statistics.fmean(values[max(0, i - window + 1) : i + 1]) for i in range(len(values))]


def recovered_at(means: Sequence[float], limit: float) -> int | None:
    """1-based index of the first run from which every later mean is within ``limit``."""
    for i in range(len(means)):
        if all(m <= limit for m in means[i:]):
            return i + 1
    return None


def shift_table(rows: list[ShiftRow]) -> str:
    head = " | ".join(f"run {n}" for n in SHIFT_REPORT)
    lines = [
        f"| strategy | before | {head} | back within 1.5x at run (5-run mean) |",
        "|---|---:|" + "---:|" * len(SHIFT_REPORT) + "---:|",
    ]
    for r in rows:
        cells = " | ".join(pct(x) for x in r.after)
        back = "-" if r.recovered_at is None else str(r.recovered_at)
        lines.append(f"| {r.strategy} | {pct(r.before)} | {cells} | {back} |")
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# 4. Hang: SLA alert lead time
# ---------------------------------------------------------------------------

HANG_TASK = "tb"
HANG_SLACKS = (1.5, 2.0, 3.0)
"""Deadline = start + slack x the chain's typical length (540 s)."""


@dataclass(frozen=True)
class HangRow:
    slack: float
    deadline_after: float
    recheck_lead: float
    """Median minutes between the alert and the deadline (negative: after it)."""
    recheck_in_time: float
    events_lead: float
    events_in_time: float


def first_crossing(points: Sequence[tuple[float, float]], deadline: float) -> float | None:
    """Offset of the first forecast past ``deadline``: when SlaTracker would alert."""
    return next((at for at, finish in points if finish > deadline), None)


async def hang_runs(reps: int, seed: int = 0) -> list[RunResult]:
    results = []
    for rep in range(reps):
        rng = random.Random(f"hang-{rep}-{seed}")
        bench = Bench(CHAIN, 2)
        await bench.warm_up(MODERATE, rng)
        durations = MODERATE.sample(CHAIN.base, rng)
        durations[HANG_TASK] = HANG_SEC
        span = sum(durations.values())
        probes = [RECHECK_SEC * k for k in range(1, int(span // RECHECK_SEC) + 1)]
        results.append(await bench.run(durations, probes))
    return results


def bench_hang(results: Sequence[RunResult]) -> list[HangRow]:
    rows = []
    for slack in HANG_SLACKS:
        deadline_after = slack * CHAIN.total_base
        recheck: list[float] = []
        events: list[float] = []
        for r in results:
            deadline = r.start + deadline_after
            # The service sees both: forecasts after successes and periodic re-checks.
            both = sorted(
                [(p.at, p.finish_at) for p in r.probes] + r.after_success, key=lambda x: x[0]
            )
            for points, out in ((both, recheck), (r.after_success, events)):
                at = first_crossing(points, deadline)
                # No crossing at all cannot happen here: the run ends past the deadline.
                out.append(deadline_after - (at if at is not None else r.finish - r.start))
        rows.append(
            HangRow(
                slack,
                deadline_after,
                statistics.median(recheck) / 60,
                sum(1 for x in recheck if x > 0) / len(recheck),
                statistics.median(events) / 60,
                sum(1 for x in events if x > 0) / len(events),
            )
        )
    return rows


def hang_table(rows: list[HangRow]) -> str:
    lines = [
        "| deadline | with re-check: lead | in time | events only: lead | in time |",
        "|---|---:|---:|---:|---:|",
    ]
    for r in rows:
        lines.append(
            f"| {r.slack:g}x typical ({r.deadline_after / 60:.0f} min) "
            f"| {r.recheck_lead:+.1f} min | {pct(r.recheck_in_time)} "
            f"| {r.events_lead:+.1f} min | {pct(r.events_in_time)} |"
        )
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# 5. Overrun alert: false alarms and time to report a hang
# ---------------------------------------------------------------------------

OVERRUN_FACTORS = (2.0, 3.0, 5.0)
HEAVY = Noise(jitter=0.5, outlier_p=0.15)
FALSE_ALARM_PROBE_SEC = 30.0


@dataclass(frozen=True)
class OverrunRow:
    factor: float
    false_moderate: float
    """Share of ordinary runs with at least one [SLOW]."""
    false_heavy: float
    detect_min: float
    """Median minutes from the start of a 1 h hang to its [SLOW]."""


async def false_alarm_share(noise: Noise, factor: float, runs: int, rng: random.Random) -> float:
    bench = Bench(CHAIN, 2, overrun_factor=factor)
    await bench.warm_up(noise, rng)
    alarmed = 0
    for _ in range(runs):
        durations = noise.sample(CHAIN.base, rng)
        span = sum(durations.values())
        step = FALSE_ALARM_PROBE_SEC
        probes = [step * k for k in range(1, int(span // step) + 1)]
        r = await bench.run(durations, probes)
        alarmed += bool(r.overruns)
    return alarmed / runs


async def detection_minutes(factor: float, reps: int, seed: int, noise: Noise = MODERATE) -> float:
    delays = []
    for rep in range(reps):
        # Same seed for every factor: they are compared on the very same runs.
        rng = random.Random(f"detect-{rep}-{seed}")
        bench = Bench(CHAIN, 2, overrun_factor=factor)
        await bench.warm_up(noise, rng)
        durations = noise.sample(CHAIN.base, rng)
        durations[HANG_TASK] = HANG_SEC
        hang_start = durations["ta"]
        span = sum(durations.values())
        probes = [RECHECK_SEC * k for k in range(1, int(span // RECHECK_SEC) + 1)]
        r = await bench.run(durations, probes)
        # Only the hung task can overrun this way; [SLOW] for another is a false alarm.
        at = next((t for t in r.overruns if t > hang_start), r.finish - r.start)
        delays.append(at - hang_start)
    return statistics.median(delays) / 60


async def bench_overrun(runs: int, reps: int, seed: int = 0) -> list[OverrunRow]:
    rows = []
    for factor in OVERRUN_FACTORS:
        moderate = await false_alarm_share(MODERATE, factor, runs, random.Random(f"fa-m-{seed}"))
        heavy = await false_alarm_share(HEAVY, factor, runs, random.Random(f"fa-h-{seed}"))
        rows.append(
            OverrunRow(factor, moderate, heavy, await detection_minutes(factor, reps, seed))
        )
    return rows


def overrun_table(rows: list[OverrunRow]) -> str:
    lines = [
        "| factor | false [SLOW], jitter 20% + 5% outliers | false [SLOW], jitter 50% + 15% "
        "| 1 h hang reported after |",
        "|---:|---:|---:|---:|",
    ]
    for r in rows:
        lines.append(
            f"| {r.factor:g} | {pct(r.false_moderate)} | {pct(r.false_heavy)} "
            f"| {r.detect_min:.0f} min |"
        )
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# 6. Monte Carlo: calibration, accuracy of p50, deadline probability, cost
# ---------------------------------------------------------------------------

MC_TRIALS = 1000  # MonteCarloEngine's default
MC_ROWS: list[tuple[str, Noise]] = [
    ("jitter 20%", Noise(0.2)),
    ("jitter 20%, outliers 5%", MODERATE),
    ("jitter 50%, outliers 15%", HEAVY),
    ("two modes: half the runs 5x", Noise(0.2, slow_mode_p=0.5)),
]
DEADLINE_SAMPLES = 2000


@dataclass(frozen=True)
class McRow:
    label: str
    point_abs: tuple[float, ...]
    """Mean |relative error| of the point forecast (``finish_at``) at each probe."""
    p50_abs: tuple[float, ...]
    """The same for the Monte Carlo p50."""
    below_p50: tuple[float, ...]
    """Share of runs that finished by p50 (nominal 50 %), at each probe."""
    below_p90: tuple[float, ...]
    """Share of runs that finished by p90 (nominal 90 %), at each probe."""
    brier_mc: float
    """Brier score of deadline_probability against "finished by the deadline"."""
    brier_point: float
    """The same for the point forecast read as 0 / 1: "finish_at is before the deadline"."""
    brier_base: float
    """The same for a constant: the share of runs on time over the whole row."""
    brier_mc_late: float
    """Brier score of deadline_probability at the last probe (75 % of the run) only."""
    calibration_mc: float
    """Calibration error of deadline_probability: see ``calibration_error``."""
    ms_mc: float
    """Median wall-clock milliseconds of one forecast with Monte Carlo."""
    ms_point: float


def median_makespan(pipeline: Pipeline, workers: int, noise: Noise, rng: random.Random) -> float:
    """Deadline that half the runs meet: the median makespan under ``noise``."""
    spans = []
    for _ in range(DEADLINE_SAMPLES):
        d = noise.sample(pipeline.base, rng)
        spans.append(
            simulate(
                pipeline.spec.dag.children,
                pipeline.spec.dag.parents,
                workers,
                finished_at={},
                running_until={},
                duration=d.__getitem__,
                priority=fifo,
                now=0.0,
            ).finish_at
        )
    return statistics.median(spans)


async def mc_runs(
    pipeline: Pipeline,
    workers: int,
    noise: Noise,
    runs: int,
    seed: str,
    *,
    mc_trials: int | None,
    deadline_after: float,
) -> list[RunResult]:
    """Like ``accuracy_runs``, with a deadline and optionally Monte Carlo."""
    rng = random.Random(seed)  # same runs with and without Monte Carlo
    bench = Bench(
        pipeline,
        workers,
        mc_trials=mc_trials,
        mc_seed=f"{seed}-engine",
        deadline_after=deadline_after,
    )
    await bench.warm_up(noise, rng)
    results = []
    for _ in range(runs):
        durations = noise.sample(pipeline.base, rng)
        results.append(
            await bench.run(durations, probes_at_fractions(pipeline, durations, workers))
        )
    return results


def brier(pairs: Sequence[tuple[float, bool]]) -> float:
    return statistics.fmean((p - float(y)) ** 2 for p, y in pairs)


CALIBRATION_BINS = 5


def calibration_error(pairs: Sequence[tuple[float, bool]], bins: int = CALIBRATION_BINS) -> float:
    """How far stated probabilities are from what happens (0 = perfectly calibrated).

    Probabilities go into ``bins`` equal-width bins; in each, the gap between the mean
    probability and the share of ``True`` outcomes, weighted by the bin's size. "80 %"
    that comes true 60 % of the time adds 0.2 for its share of the forecasts.
    """
    grouped: list[list[tuple[float, bool]]] = [[] for _ in range(bins)]
    for prob, y in pairs:
        grouped[min(int(prob * bins), bins - 1)].append((prob, y))
    return sum(
        len(g) * abs(statistics.fmean(q for q, _ in g) - statistics.fmean(y for _, y in g))
        for g in grouped
        if g
    ) / len(pairs)


def rel(r: RunResult, probe: Probe, value: float) -> float:
    return (value - r.finish) / (r.finish - (r.start + probe.at))


async def bench_mc(runs: int, seed: int = 0, trials: int = MC_TRIALS) -> list[McRow]:
    rows = []
    for label, noise in MC_ROWS:
        deadline_after = median_makespan(WIDE, 2, noise, random.Random(f"dl-{label}-{seed}"))
        run_seed = f"mc-{label}-{seed}"
        with_mc = await mc_runs(
            WIDE, 2, noise, runs, run_seed, mc_trials=trials, deadline_after=deadline_after
        )
        without = await mc_runs(
            WIDE, 2, noise, runs, run_seed, mc_trials=None, deadline_after=deadline_after
        )
        probes = range(len(PROBE_FRACTIONS))
        point_abs, p50_abs, below_p50, below_p90 = [], [], [], []
        for i in probes:
            pairs = [(r, r.probes[i]) for r in with_mc]
            point_abs.append(mean_abs([rel(r, p, p.finish_at) for r, p in pairs]))
            p50_abs.append(mean_abs([rel(r, p, p.p50_at or 0.0) for r, p in pairs]))
            below_p50.append(statistics.fmean(r.finish <= (p.p50_at or 0.0) for r, p in pairs))
            below_p90.append(statistics.fmean(r.finish <= (p.p90_at or 0.0) for r, p in pairs))
        on_time = [r.finish <= r.start + deadline_after for r in with_mc]
        base_rate = statistics.fmean(on_time)
        mc_pairs, point_pairs, base_pairs, late_pairs = [], [], [], []
        for r, y in zip(with_mc, on_time, strict=True):
            late_pairs.append((r.probes[-1].deadline_probability or 0.0, y))
            for p in r.probes:
                mc_pairs.append((p.deadline_probability or 0.0, y))
                point_pairs.append((float(p.finish_at <= r.start + deadline_after), y))
                base_pairs.append((base_rate, y))
        rows.append(
            McRow(
                label,
                tuple(point_abs),
                tuple(p50_abs),
                tuple(below_p50),
                tuple(below_p90),
                brier(mc_pairs),
                brier(point_pairs),
                brier(base_pairs),
                brier(late_pairs),
                calibration_error(mc_pairs),
                1000 * statistics.median(p.seconds for r in with_mc for p in r.probes),
                1000 * statistics.median(p.seconds for r in without for p in r.probes),
            )
        )
    return rows


def mc_accuracy_table(rows: list[McRow]) -> str:
    lines = [
        "| task noise | point 25 / 50 / 75% | MC p50 25 / 50 / 75% | by p50 (50%) | by p90 (90%) |",
        "|---|---:|---:|---:|---:|",
    ]
    for r in rows:
        lines.append(
            f"| {r.label} | {' / '.join(pct(x) for x in r.point_abs)} "
            f"| {' / '.join(pct(x) for x in r.p50_abs)} "
            f"| {' / '.join(pct(x) for x in r.below_p50)} "
            f"| {' / '.join(pct(x) for x in r.below_p90)} |"
        )
    return "\n".join(lines)


def mc_deadline_table(rows: list[McRow]) -> str:
    lines = [
        "| task noise | Brier: MC probability | at 75% | point forecast, 0/1 "
        "| constant base rate | MC calibration error | ms per forecast: MC | point |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for r in rows:
        lines.append(
            f"| {r.label} | {r.brier_mc:.3f} | {r.brier_mc_late:.3f} | {r.brier_point:.3f} "
            f"| {r.brier_base:.3f} | {r.calibration_mc:.3f} | {r.ms_mc:.1f} | {r.ms_point:.2f} |"
        )
    return "\n".join(lines)


# ---------------------------------------------------------------------------


async def run_all(
    runs: int, out: Callable[[str], None] = print, *, mc_trials: int = MC_TRIALS
) -> None:
    reps_shift = max(3, runs // 10)
    reps_hang = max(3, runs // 2)

    out(f"\n1. Noise: wide graph, 2 workers, {runs} runs per row.")
    out("Mean |error| as a share of the time really left, at 25 / 50 / 75 % of the run.\n")
    out(noise_table(await bench_noise(runs)))

    out(
        f"\n2. Shape: simulation vs CPM at 25 % of the run, "
        f"jitter 20% + 5% outliers, {runs} runs.\n"
    )
    out(shape_table(await bench_shape(runs)))

    out(
        f"\n3. Shift: every task {SHIFT_FACTOR:g}x slower for good after {SHIFT_BEFORE} runs; "
        f"mean |error| at 25 % of the run, {reps_shift} repetitions.\n"
    )
    out(shift_table(await bench_shift(reps_shift)))

    out(
        f"\n4. Hang: chain, task {HANG_TASK} hangs for {HANG_SEC / 60:.0f} min; "
        f"re-check every {RECHECK_SEC:.0f} s; median over {reps_hang} runs.\n"
    )
    out(hang_table(bench_hang(await hang_runs(reps_hang))))

    out(
        f"\n5. [SLOW] alert: chain, {runs} ordinary runs per cell; "
        f"hang detection over {reps_hang} runs.\n"
    )
    out(overrun_table(await bench_overrun(runs, reps_hang)))

    mc_rows = await bench_mc(runs, trials=mc_trials)
    out(
        f"\n6. Monte Carlo ({mc_trials} trials): wide graph, 2 workers, {runs} runs per row; "
        "deadline = median makespan, so about half the runs are late.\n"
        "Mean |error| of the point forecast and of the MC p50; share of runs that "
        "finished by p50 and by p90.\n"
    )
    out(mc_accuracy_table(mc_rows))
    out(
        "\nDeadline probability: Brier score (lower is better; 0.25 = a coin), pooled "
        "over the three probes and at 75 % alone; calibration error (0 = stated "
        f"probabilities come true as often as stated, {CALIBRATION_BINS} bins); "
        "cost of one forecast.\n"
    )
    out(mc_deadline_table(mc_rows))


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Forecast accuracy on simulated time")
    parser.add_argument(
        "--runs", type=int, default=DEFAULT_RUNS, help=f"runs per cell (default {DEFAULT_RUNS})"
    )
    parser.add_argument("--quick", action="store_true", help="20 runs per cell: a smoke run")
    args = parser.parse_args(argv)
    asyncio.run(run_all(20 if args.quick else args.runs))


if __name__ == "__main__":
    main()
