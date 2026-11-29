"""Forecaster: orchestrates the forecast on every pipeline event (PLAN.md 5.9.5).

The Forecaster subscribes to the EventBus and re-runs the CPM + simulation
on every RunSucceeded/RunFailed/RunStarted event.  Errors inside are logged
and swallowed so that a broken forecast never affects task execution.

Snapshot saving (PLAN.md 5.9.7): when a run crosses the 25 / 50 / 75 %
completion milestones, six snapshots (CPM x simulation x 3 strategies) are
written to ``forecast_snapshots`` via the RunRepository port.

Stage 5b adds:
  - ``conditional_remaining``: data-driven remaining estimate (with heuristic
    fallback when fewer than 3 survivors).
  - Additional "sim_cond_remaining" snapshots for the remaining-method comparison.
  - ``MonteCarloEngine`` integration: p50/p90 and deadline_probability in
    PipelineForecast; three "montecarlo" snapshots (p10/p50/p90) per milestone.

Stage 6: bottom levels for the ``lcpf`` policy. Levels need duration estimates, and
the estimates live here, so the forecaster computes them (O(V + E) per pipeline) and
hands them to ``on_bottom_levels`` whenever they may change: when it first sees a run
of a pipeline and after every success (a new duration in the history). In production
that callback is ``Lcpf.update``, the very instance the dispatcher and the simulator
both use. The core still does not call the forecaster: the forecaster only writes into
the policy object, and a failure here leaves the old levels in place.

Time accounting:
  ``finished_at`` dict holds wall-clock finish times (seconds).
  ``running_since``  dict holds the ``clock.now()`` reading at the moment
  RunStarted was received — a good approximation of the monotonic start —
  so elapsed = clock.now() - running_since[task_id].

Periodic re-check: events alone leave the forecast frozen while a task runs, and the
SLA is checked only when a task succeeds. A task that hangs for an hour publishes
nothing for an hour, so the deadline alert would come after it finishes, often past
the deadline. With ``recheck_interval_sec`` set, ``start`` launches a loop that
re-forecasts every active run and checks its SLA at that interval. Together with
``overrun_remaining`` (a hanging task moves the forecast later) the alert fires while
there is still time to act. ``recheck`` is public so tests can drive it directly.

The re-check also publishes ``TaskOverrun`` for a running task that has outrun its
whole history and its median by ``overrun_factor``: a hang worth knowing about whether
or not the run has a deadline. After that it reminds each time the threshold doubles
(3, 6, 12, 24 medians with the default factor), so an hour-long hang is a handful of
messages, not one that scrolls away and not one a minute.
"""

from __future__ import annotations

import asyncio
import contextlib
import logging
from collections import deque
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Literal

from taskflow.core.dag import topo_sort
from taskflow.core.events import (
    EventBus,
    PipelineFinished,
    RunFailed,
    RunRetryScheduled,
    RunStarted,
    RunSucceeded,
    SlaAtRisk,
    SlaRecovered,
    TaskOverrun,
)
from taskflow.core.forecast.critical_path import bottom_levels, critical_path
from taskflow.core.forecast.estimator import MIN_HISTORY, DurationEstimator
from taskflow.core.forecast.montecarlo import MonteCarloEngine, MonteCarloResult
from taskflow.core.forecast.remaining import (
    conditional_remaining,
    heuristic_remaining,
    is_overrun,
    overrun_remaining,
)
from taskflow.core.forecast.simulator import simulate
from taskflow.core.forecast.sla import SlaTracker
from taskflow.core.policies import Priority
from taskflow.core.ports import Clock, RunRepository
from taskflow.core.registry import PipelineSpec
from taskflow.models import RunStatus

if TYPE_CHECKING:
    pass

logger = logging.getLogger(__name__)

_MILESTONES = (0.25, 0.5, 0.75)
_STRATEGIES: tuple[Literal["median", "ewma", "p90"], ...] = ("median", "ewma", "p90")
# How many complete pipeline runs to keep for MC bootstrap.
_RUN_HISTORY_SIZE = 50
# Minimum samples in the conditional remaining tail before using it.
_COND_MIN_TAIL = 3


@dataclass(frozen=True)
class PipelineForecast:
    """Snapshot of the forecast for one pipeline run.

    ``finish_at``: simulation result — primary forecast (wall time).
    ``cpm_finish_at``: critical-path lower bound (ignores worker limit).
    ``confidence``: minimum confidence across tasks on the critical path.
    ``preliminary``: True when confidence == "low" (little history).
    ``p50_at``, ``p90_at``: Monte Carlo quantiles (None when MC is not wired).
    ``deadline_probability``: MC probability of finishing before the deadline.
    ``task_finish_at``: per unfinished task, its finish in the same simulation as
    ``finish_at`` (wall time). Running tasks finish at their estimated remaining time,
    waiting ones after their parents and a free worker slot.
    ``task_start_at``: per task not started yet, its start in that simulation.
    """

    finish_at: float
    cpm_finish_at: float
    critical_path: list[str]
    bottleneck: str
    confidence: Literal["high", "moderate", "low"]
    preliminary: bool
    p50_at: float | None = None
    p90_at: float | None = None
    deadline_probability: float | None = None
    task_finish_at: dict[str, float] = field(default_factory=dict)
    task_start_at: dict[str, float] = field(default_factory=dict)


@dataclass
class _RunState:
    """In-memory forecast state for one active pipeline run."""

    run_id: int
    spec: PipelineSpec
    deadline: float | None
    finished_at: dict[str, float] = field(default_factory=dict)
    running_since: dict[str, float] = field(default_factory=dict)
    saved_milestones: set[float] = field(default_factory=set)
    next_overrun_at: dict[str, float] = field(default_factory=dict)
    """Running tasks already reported as overrun -> elapsed seconds of the next reminder.

    Cleared when the attempt ends, so a new attempt starts from the first alert again.
    """

    @property
    def total_tasks(self) -> int:
        return len(self.spec.tasks)

    @property
    def done_count(self) -> int:
        return len(self.finished_at)

    @property
    def progress(self) -> float:
        total = self.total_tasks
        return self.done_count / total if total else 0.0


class Forecaster:
    """Event-driven forecast for active pipeline runs.

    ``get_pipeline_spec`` is a callable that returns the PipelineSpec for an
    active run; it is called once per run when the first RunStarted is seen.
    In production it is wired to ``coordinator.active_pipeline(run_id).spec``.

    ``workers`` must match the coordinator's ``max_concurrent`` so the
    simulator uses the same constraint as the real dispatcher (PLAN.md 3.2.6).

    ``mc_engine`` is optional (stage 5b).  When provided, every forecast
    includes p50/p90 and deadline_probability from Monte Carlo.

    ``on_bottom_levels`` is optional (stage 6): receives ``task_id -> bottom level``
    of a pipeline whenever its estimates may have changed; ``Lcpf.update`` in
    production when the ``lcpf`` policy is configured.

    ``get_pipeline_deadline`` returns the deadline (wall seconds) of an active run, or
    ``None`` if it has none; read once per run, next to the spec. In production it is
    ``coordinator.active_pipeline(run_id).record.deadline_at``: the coordinator computes
    the deadline when the run starts. Without it the SLA check never runs.

    ``overrun_factor``: how many medians a running task must exceed (besides its
    longest recorded run) before the re-check reports it as ``TaskOverrun``; reminders
    follow each time that threshold doubles.

    ``recheck_interval_sec`` turns on the periodic re-check (``start`` / ``stop``, so
    the forecaster is a ``Lifecycle``); ``None`` keeps the forecast purely event-driven.
    """

    def __init__(
        self,
        estimator: DurationEstimator,
        repo: RunRepository,
        clock: Clock,
        workers: int,
        priority: Priority,
        get_pipeline_spec: Callable[[int], PipelineSpec | None],
        *,
        remaining_k: float = 0.25,
        recovered_margin_sec: float = 120.0,
        renotify_delta_sec: float = 300.0,
        mc_engine: MonteCarloEngine | None = None,
        on_bottom_levels: Callable[[Mapping[str, float]], None] | None = None,
        get_pipeline_deadline: Callable[[int], float | None] | None = None,
        recheck_interval_sec: float | None = None,
        overrun_factor: float = 3.0,
    ) -> None:
        self._estimator = estimator
        self._repo = repo
        self._clock = clock
        self._workers = workers
        self._priority = priority
        self._get_spec = get_pipeline_spec
        self._get_deadline = get_pipeline_deadline
        self._remaining_k = remaining_k
        self._recovered_margin_sec = recovered_margin_sec
        self._renotify_delta_sec = renotify_delta_sec
        self._mc_engine = mc_engine
        self._on_bottom_levels = on_bottom_levels
        self._run_states: dict[int, _RunState] = {}
        self._forecasts: dict[int, PipelineForecast] = {}
        self._sla_trackers: dict[int, SlaTracker] = {}
        # Per-run accumulator for MC bootstrap (task_id -> duration within one run).
        self._pipeline_durations: dict[int, dict[str, float]] = {}
        # Completed successful runs for MC bootstrap, oldest first.
        self._run_history: deque[dict[str, float]] = deque(maxlen=_RUN_HISTORY_SIZE)
        self._bus: EventBus | None = None
        self._recheck_interval = recheck_interval_sec
        self._overrun_factor = overrun_factor
        self._recheck_stop = asyncio.Event()
        self._recheck_task: asyncio.Task[None] | None = None

    def subscribe(self, bus: EventBus) -> None:
        """Subscribe to the events that drive re-forecast."""
        self._bus = bus
        bus.subscribe(RunStarted, self._on_started)
        bus.subscribe(RunSucceeded, self._on_succeeded)
        bus.subscribe(RunFailed, self._on_failed)
        bus.subscribe(RunRetryScheduled, self._on_retry_scheduled)
        bus.subscribe(PipelineFinished, self._on_finished)

    def get_forecast(self, pipeline_run_id: int) -> PipelineForecast | None:
        return self._forecasts.get(pipeline_run_id)

    # -- periodic re-check ------------------------------------------------------------

    async def start(self) -> None:
        """Launch the re-check loop if ``recheck_interval_sec`` is set (idempotent)."""
        if self._recheck_interval is None or self._recheck_task is not None:
            return
        self._recheck_stop.clear()
        self._recheck_task = asyncio.create_task(
            self._recheck_forever(self._recheck_interval), name="forecast-recheck"
        )

    async def stop(self) -> None:
        """Stop the loop; a re-check in progress finishes first (its alert is not lost)."""
        if self._recheck_task is None:
            return
        self._recheck_stop.set()
        with contextlib.suppress(asyncio.CancelledError):
            await self._recheck_task
        self._recheck_task = None

    async def recheck(self) -> None:
        """Re-forecast every active run and check its SLA.

        Runs that finish while an earlier one is being checked are skipped: checking
        them would recreate the SLA tracker ``_on_finished`` just dropped.
        """
        for run_id in list(self._run_states):
            state = self._run_states.get(run_id)
            if state is None:
                continue
            self._recalculate(state)
            await self._check_sla(state)
            await self._check_overruns(state)

    async def _recheck_forever(self, interval: float) -> None:
        while True:
            next_at = self._clock.now() + interval
            if await self._clock.sleep_until(next_at, self._recheck_stop):
                return
            try:
                await self.recheck()
            except Exception:
                # The loop must outlive one bad re-check, or the alerts stop silently.
                logger.exception("forecast: periodic re-check failed")

    async def warm_up(self) -> None:
        """Load history from storage and register known tasks (called at startup)."""
        try:
            history = await self._repo.task_duration_history()
            for task_id, durations in history.items():
                for d in durations:
                    self._estimator.add_duration(task_id, d)
        except Exception:
            logger.exception("warm_up failed; forecasts will start with low confidence")
        if self._mc_engine is not None:
            try:
                run_history = await self._repo.run_duration_history()
                for run in run_history:
                    self._run_history.append(run)
            except Exception:
                logger.exception("warm_up: run_duration_history failed; MC bootstrap starts empty")

    # -- subscribers ------------------------------------------------------------------

    def _on_started(self, event: RunStarted) -> None:
        try:
            state = self._ensure_state(event.pipeline_run_id)
            if state is None:
                return
            state.running_since[event.task_id] = self._clock.now()
            state.next_overrun_at.pop(event.task_id, None)  # a new attempt may alert again
            self._recalculate(state)
        except Exception:
            logger.exception(
                "forecast: _on_started failed", extra={"run_id": event.pipeline_run_id}
            )

    async def _on_succeeded(self, event: RunSucceeded) -> None:
        try:
            state = self._run_states.get(event.pipeline_run_id)
            if state is None:
                return
            state.running_since.pop(event.task_id, None)
            state.next_overrun_at.pop(event.task_id, None)
            state.finished_at[event.task_id] = event.finished_at
            # Only SUCCESS durations feed the estimator.
            self._estimator.add_duration(event.task_id, event.duration)
            # Accumulate for MC bootstrap.
            self._pipeline_durations.setdefault(event.pipeline_run_id, {})[event.task_id] = (
                event.duration
            )
            self._publish_levels(state)
            self._recalculate(state)
            await self._maybe_save_snapshots(state)
            await self._check_sla(state)
        except Exception:
            logger.exception(
                "forecast: _on_succeeded failed", extra={"run_id": event.pipeline_run_id}
            )

    def _on_failed(self, event: RunFailed) -> None:
        try:
            state = self._run_states.get(event.pipeline_run_id)
            if state is None:
                return
            state.running_since.pop(event.task_id, None)
            state.next_overrun_at.pop(event.task_id, None)
            self._recalculate(state)
        except Exception:
            logger.exception("forecast: _on_failed failed", extra={"run_id": event.pipeline_run_id})

    def _on_retry_scheduled(self, event: RunRetryScheduled) -> None:
        # Task is waiting for its backoff; treat as pending with full estimate.
        try:
            state = self._run_states.get(event.pipeline_run_id)
            if state is None:
                return
            state.running_since.pop(event.task_id, None)
            state.next_overrun_at.pop(event.task_id, None)
            self._recalculate(state)
        except Exception:
            logger.exception(
                "forecast: _on_retry_scheduled failed", extra={"run_id": event.pipeline_run_id}
            )

    def _on_finished(self, event: PipelineFinished) -> None:
        # Save complete successful run to MC bootstrap pool.
        if event.status is RunStatus.SUCCESS:
            run_dur = self._pipeline_durations.get(event.pipeline_run_id)
            if run_dur:
                self._run_history.append(run_dur)
        self._pipeline_durations.pop(event.pipeline_run_id, None)
        self._run_states.pop(event.pipeline_run_id, None)
        self._sla_trackers.pop(event.pipeline_run_id, None)
        # Keep the last forecast; the API may still want it after the run ends.

    # -- core logic -------------------------------------------------------------------

    def _ensure_state(self, pipeline_run_id: int) -> _RunState | None:
        if pipeline_run_id in self._run_states:
            return self._run_states[pipeline_run_id]
        spec = self._get_spec(pipeline_run_id)
        if spec is None:
            logger.warning("forecast: no spec for run %d (run already finished?)", pipeline_run_id)
            return None
        # Register all tasks so the estimator knows handler/timeout for fallback.
        for task_id, task in spec.tasks.items():
            self._estimator.register_task(task_id, task.handler, task.timeout)
        deadline = self._get_deadline(pipeline_run_id) if self._get_deadline else None
        state = _RunState(run_id=pipeline_run_id, spec=spec, deadline=deadline)
        self._run_states[pipeline_run_id] = state
        # Here, on the root's RunStarted: the bus delivers it before the root can
        # finish, so the levels are in place before any child becomes ready.
        self._publish_levels(state)
        return state

    def _publish_levels(self, state: _RunState) -> None:
        """Recompute the pipeline's bottom levels from current estimates and hand them
        to ``on_bottom_levels``. Estimates use the default strategy, the same one the
        forecast simulates with."""
        if self._on_bottom_levels is None:
            return
        try:
            dag = state.spec.dag
            levels = bottom_levels(
                topo_sort(dag.children),
                dag.children,
                lambda task_id: self._estimator.estimate(task_id).duration,
            )
            self._on_bottom_levels(levels)
        except Exception:
            # Stale levels only make lcpf pick a less ideal task; never fail the event.
            logger.exception("forecast: bottom levels failed", extra={"run_id": state.run_id})

    def _recalculate(self, state: _RunState) -> None:
        try:
            self._forecasts[state.run_id] = self._compute_forecast(state)
        except Exception:
            logger.exception("forecast: _recalculate failed", extra={"run_id": state.run_id})

    def _compute_running_until(
        self,
        state: _RunState,
        now_wall: float,
        now_mono: float,
        *,
        use_conditional: bool,
        strategy: Literal["median", "ewma", "p90"] | None = None,
    ) -> dict[str, float]:
        """Compute estimated wall-clock finish time for each running task.

        ``strategy`` (default: the estimator's) drives both the estimate and the
        conditional remaining time, so a strategy is applied the same way to pending
        and to running tasks.
        """
        strat = strategy or self._estimator.strategy
        running_until: dict[str, float] = {}
        for task_id, mono_start in state.running_since.items():
            est = self._estimator.estimate(task_id, strategy=strat)
            elapsed = now_mono - mono_start
            if use_conditional:
                stats = self._estimator.get_stats(task_id)
                samples = list(stats.samples()) if stats else []
                rem = conditional_remaining(
                    elapsed,
                    samples,
                    min_tail=_COND_MIN_TAIL,
                    q=0.9 if strat == "p90" else 0.5,
                    weights=stats.recency_weights() if stats and strat == "ewma" else None,
                )
                if rem is None and is_overrun(elapsed, samples, est.duration):
                    task = state.spec.tasks.get(task_id)
                    timeout = task.timeout if task is not None else 2 * est.duration
                    rem = overrun_remaining(elapsed, timeout)
                elif rem is None:
                    rem = heuristic_remaining(elapsed, est.duration, self._remaining_k)
            else:
                rem = heuristic_remaining(elapsed, est.duration, self._remaining_k)
            running_until[task_id] = now_wall + rem
        return running_until

    def _compute_forecast(self, state: _RunState) -> PipelineForecast:
        dag = state.spec.dag
        order = topo_sort(dag.children)
        now_wall = self._clock.wall()
        now_mono = self._clock.now()

        # Use conditional remaining when history is available; heuristic as fallback.
        running_until = self._compute_running_until(state, now_wall, now_mono, use_conditional=True)

        def duration(task_id: str) -> float:
            return self._estimator.estimate(task_id).duration

        cpm_result = critical_path(
            order,
            dag.children,
            dag.parents,
            duration,
            now_wall,
            finished_at=state.finished_at,
            running_until=running_until,
        )

        sim_result = simulate(
            dag.children,
            dag.parents,
            self._workers,
            finished_at=state.finished_at,
            running_until=running_until,
            duration=duration,
            priority=self._priority,
            now=now_wall,
        )

        cp = cpm_result.path
        bottleneck = cp[-1] if cp else (order[-1] if order else "")
        confidence = _min_confidence(cp, self._estimator)
        preliminary = confidence == "low"

        p50_at: float | None = None
        p90_at: float | None = None
        deadline_prob: float | None = None

        mc = self._monte_carlo(state, running_until, now_wall, now_mono)
        if mc is not None:
            p50_at = mc.p50_at
            p90_at = mc.p90_at
            deadline_prob = mc.deadline_probability

        return PipelineForecast(
            finish_at=sim_result.finish_at,
            cpm_finish_at=cpm_result.finish_at,
            critical_path=cp,
            bottleneck=bottleneck,
            confidence=confidence,
            preliminary=preliminary,
            p50_at=p50_at,
            p90_at=p90_at,
            deadline_probability=deadline_prob,
            task_finish_at={
                t: at for t, at in sim_result.finish_times.items() if t not in state.finished_at
            },
            # A pending task holds a slot for exactly duration(t) in the simulation.
            task_start_at={
                t: at - duration(t)
                for t, at in sim_result.finish_times.items()
                if t not in state.finished_at and t not in running_until
            },
        )

    def _monte_carlo(
        self,
        state: _RunState,
        running_until: dict[str, float],
        now_wall: float,
        now_mono: float,
    ) -> MonteCarloResult | None:
        """The Monte Carlo forecast for ``state``, or ``None`` when no engine is wired.

        Also ``None`` while any unfinished task has fewer than ``MIN_HISTORY`` runs of
        its own: the engine would draw 0 s for a task without samples, and a
        probability built on a guess reads as more certain than the point forecast,
        which at least says it is preliminary. The fields stay empty until the
        history is there, as with the engine off.

        ``running_until`` (the point estimate) stays the fallback for running tasks
        whose history is too short to sample their remaining time from.
        """
        if self._mc_engine is None:
            return None
        dag = state.spec.dag
        task_samples: dict[str, list[float]] = {}
        for t in dag.children:
            if t in state.finished_at:
                continue
            stats = self._estimator.get_stats(t)
            if stats is None or len(stats.window) < MIN_HISTORY:
                return None
            task_samples[t] = list(stats.samples())
        return self._mc_engine.run(
            dag.children,
            dag.parents,
            self._workers,
            state.finished_at,
            running_until,
            task_samples=task_samples,
            run_history=list(self._run_history),
            priority=self._priority,
            now=now_wall,
            deadline=state.deadline,
            running_elapsed={t: now_mono - start for t, start in state.running_since.items()},
        )

    async def _maybe_save_snapshots(self, state: _RunState) -> None:
        """Save forecast snapshots at the 25/50/75 % completion milestones.

        Saves per milestone:
        - 6 snapshots: (cpm | simulation) x (median | ewma | p90)
        - 3 snapshots: sim_cond_remaining x (median | ewma | p90)
        - 3 snapshots: montecarlo x (p10 | p50 | p90) when MC is wired
        """
        progress = state.progress
        for milestone in _MILESTONES:
            if milestone in state.saved_milestones:
                continue
            if progress >= milestone:
                state.saved_milestones.add(milestone)
                now_wall = self._clock.wall()
                now_mono = self._clock.now()
                dag = state.spec.dag
                order = topo_sort(dag.children)

                for strategy in _STRATEGIES:
                    running_until_h = self._compute_running_until(
                        state, now_wall, now_mono, use_conditional=False, strategy=strategy
                    )
                    running_until_c = self._compute_running_until(
                        state, now_wall, now_mono, use_conditional=True, strategy=strategy
                    )

                    def dur(
                        task_id: str,
                        _s: Literal["median", "ewma", "p90"] = strategy,
                    ) -> float:
                        return self._estimator.estimate(task_id, strategy=_s).duration

                    cpm_f = critical_path(
                        order,
                        dag.children,
                        dag.parents,
                        dur,
                        now_wall,
                        finished_at=state.finished_at,
                        running_until=running_until_h,
                    ).finish_at

                    sim_h_f = simulate(
                        dag.children,
                        dag.parents,
                        self._workers,
                        finished_at=state.finished_at,
                        running_until=running_until_h,
                        duration=dur,
                        priority=self._priority,
                        now=now_wall,
                    ).finish_at

                    sim_c_f = simulate(
                        dag.children,
                        dag.parents,
                        self._workers,
                        finished_at=state.finished_at,
                        running_until=running_until_c,
                        duration=dur,
                        priority=self._priority,
                        now=now_wall,
                    ).finish_at

                    for method, predicted in (
                        ("cpm", cpm_f),
                        ("simulation", sim_h_f),
                        ("sim_cond_remaining", sim_c_f),
                    ):
                        await self._repo.save_forecast_snapshot(
                            pipeline_run_id=state.run_id,
                            taken_at=now_wall,
                            progress=milestone,
                            method=method,
                            strategy=strategy,
                            predicted_finish_at=predicted,
                        )

                # Monte Carlo snapshots (not strategy-keyed; use p10/p50/p90 as strategy).
                mc = self._monte_carlo(
                    state,
                    self._compute_running_until(state, now_wall, now_mono, use_conditional=True),
                    now_wall,
                    now_mono,
                )
                if mc is not None:
                    for quantile_label, predicted in (
                        ("p10", mc.p10_at),
                        ("p50", mc.p50_at),
                        ("p90", mc.p90_at),
                    ):
                        await self._repo.save_forecast_snapshot(
                            pipeline_run_id=state.run_id,
                            taken_at=now_wall,
                            progress=milestone,
                            method="montecarlo",
                            strategy=quantile_label,
                            predicted_finish_at=predicted,
                        )

    async def _check_sla(self, state: _RunState) -> None:
        forecast = self._forecasts.get(state.run_id)
        if forecast is None or state.deadline is None or self._bus is None:
            return
        tracker = self._sla_trackers.get(state.run_id)
        if tracker is None:
            tracker = SlaTracker(
                deadline=state.deadline,
                recovered_margin_sec=self._recovered_margin_sec,
                renotify_delta_sec=self._renotify_delta_sec,
            )
            self._sla_trackers[state.run_id] = tracker
        result = tracker.check(forecast.finish_at, confidence=forecast.confidence)
        if result.action == "risk":
            await self._bus.publish(
                SlaAtRisk(
                    pipeline_run_id=state.run_id,
                    root_task=state.spec.root,
                    late_by=result.late_by,
                    bottleneck=forecast.bottleneck,
                    preliminary=result.preliminary,
                    deadline_probability=forecast.deadline_probability,
                )
            )
        elif result.action == "recovered":
            await self._bus.publish(
                SlaRecovered(
                    pipeline_run_id=state.run_id,
                    root_task=state.spec.root,
                )
            )

    async def _check_overruns(self, state: _RunState) -> None:
        """Publish ``TaskOverrun`` for running tasks far past their usual duration.

        Two conditions, both needed: longer than every recorded run (a task with a
        naturally heavy tail does not alert on its ordinary slow runs) and at least
        ``overrun_factor`` medians (a task a hair past its maximum is not a hang).
        Only tasks with ``MIN_HISTORY`` runs of their own: without history "usual"
        is a guess, and the alert would fire on every cold start.

        After the first alert, a reminder each time the threshold doubles:
        ``max(longest, overrun_factor x median)`` x 2, x 4, ... The threshold doubles,
        not the elapsed time of the last alert, so a late re-check does not shift the
        whole series later.
        """
        if self._bus is None:
            return
        now = self._clock.now()
        for task_id, mono_start in list(state.running_since.items()):
            stats = self._estimator.get_stats(task_id)
            if stats is None or len(stats.window) < MIN_HISTORY:
                continue
            elapsed = now - mono_start
            typical = stats.median()
            next_at = state.next_overrun_at.get(task_id)
            if next_at is None:
                samples = stats.samples()
                if (
                    not is_overrun(elapsed, samples, typical)
                    or elapsed < self._overrun_factor * typical
                ):
                    continue
                # ``or elapsed``: a history of zero-second runs would never double.
                threshold = max(max(samples), self._overrun_factor * typical) or elapsed
                reminder = False
            elif elapsed < next_at:
                continue
            else:
                threshold = next_at
                reminder = True
            # Past several doublings at once (re-check paused): one message, not a burst.
            while threshold <= elapsed:
                threshold *= 2
            state.next_overrun_at[task_id] = threshold
            await self._bus.publish(
                TaskOverrun(
                    pipeline_run_id=state.run_id,
                    root_task=state.spec.root,
                    task_id=task_id,
                    elapsed=elapsed,
                    typical=typical,
                    reminder=reminder,
                )
            )


# ---------------------------------------------------------------------------


_CONF_ORDER: dict[str, int] = {"high": 2, "moderate": 1, "low": 0}


def _min_confidence(
    path: list[str],
    estimator: DurationEstimator,
) -> Literal["high", "moderate", "low"]:
    """Minimum confidence across the tasks on the critical path."""
    min_level: Literal["high", "moderate", "low"] = "high"
    for task_id in path:
        est = estimator.estimate(task_id)
        if _CONF_ORDER[est.confidence] < _CONF_ORDER[min_level]:
            min_level = est.confidence
        if min_level == "low":
            break
    return min_level
