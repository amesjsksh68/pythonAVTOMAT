"""Forecaster: orchestrates the forecast on every pipeline event (PLAN.md 5.9.5).

The Forecaster subscribes to the EventBus and re-runs the CPM + simulation
on every RunSucceeded/RunFailed/RunStarted event.  Errors inside are logged
and swallowed so that a broken forecast never affects task execution.

Snapshot saving (PLAN.md 5.9.7): when a run crosses the 25 / 50 / 75 %
completion milestones, six snapshots (CPM x simulation x 3 strategies) are
written to ``forecast_snapshots`` via the RunRepository port.

Time accounting:
  ``finished_at`` dict holds wall-clock finish times (seconds).
  ``running_since``  dict holds the ``clock.now()`` reading at the moment
  RunStarted was received — a good approximation of the monotonic start —
  so elapsed = clock.now() - running_since[task_id].
"""

from __future__ import annotations

import logging
from collections.abc import Callable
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
)
from taskflow.core.forecast.critical_path import critical_path
from taskflow.core.forecast.estimator import DurationEstimator
from taskflow.core.forecast.remaining import heuristic_remaining
from taskflow.core.forecast.simulator import simulate
from taskflow.core.forecast.sla import SlaTracker
from taskflow.core.policies import Priority
from taskflow.core.ports import Clock, RunRepository
from taskflow.core.registry import PipelineSpec

if TYPE_CHECKING:
    pass

logger = logging.getLogger(__name__)

_MILESTONES = (0.25, 0.5, 0.75)
_STRATEGIES: tuple[Literal["median", "ewma", "p90"], ...] = ("median", "ewma", "p90")


@dataclass(frozen=True)
class PipelineForecast:
    """Snapshot of the forecast for one pipeline run.

    ``finish_at``: simulation result — primary forecast (wall time).
    ``cpm_finish_at``: critical-path lower bound (ignores worker limit).
    ``confidence``: minimum confidence across tasks on the critical path.
    ``preliminary``: True when confidence == "low" (little history).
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


@dataclass
class _RunState:
    """In-memory forecast state for one active pipeline run."""

    run_id: int
    spec: PipelineSpec
    deadline: float | None
    finished_at: dict[str, float] = field(default_factory=dict)
    running_since: dict[str, float] = field(default_factory=dict)
    saved_milestones: set[float] = field(default_factory=set)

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
    ) -> None:
        self._estimator = estimator
        self._repo = repo
        self._clock = clock
        self._workers = workers
        self._priority = priority
        self._get_spec = get_pipeline_spec
        self._remaining_k = remaining_k
        self._recovered_margin_sec = recovered_margin_sec
        self._renotify_delta_sec = renotify_delta_sec
        self._run_states: dict[int, _RunState] = {}
        self._forecasts: dict[int, PipelineForecast] = {}
        self._sla_trackers: dict[int, SlaTracker] = {}
        # Bus reference is kept so subscribe() is idempotent-safe.
        self._bus: EventBus | None = None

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

    async def warm_up(self) -> None:
        """Load history from storage and register known tasks (called at startup)."""
        try:
            history = await self._repo.task_duration_history()
            for task_id, durations in history.items():
                for d in durations:
                    self._estimator.add_duration(task_id, d)
        except Exception:
            logger.exception("warm_up failed; forecasts will start with low confidence")

    # -- subscribers ------------------------------------------------------------------

    def _on_started(self, event: RunStarted) -> None:
        try:
            state = self._ensure_state(event.pipeline_run_id)
            if state is None:
                return
            state.running_since[event.task_id] = self._clock.now()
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
            state.finished_at[event.task_id] = event.finished_at
            # Only SUCCESS durations feed the estimator.
            self._estimator.add_duration(event.task_id, event.duration)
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
            self._recalculate(state)
        except Exception:
            logger.exception(
                "forecast: _on_retry_scheduled failed", extra={"run_id": event.pipeline_run_id}
            )

    def _on_finished(self, event: PipelineFinished) -> None:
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
        # Find the deadline from the pipeline run's spec root task.
        state = _RunState(run_id=pipeline_run_id, spec=spec, deadline=None)
        self._run_states[pipeline_run_id] = state
        return state

    def _recalculate(self, state: _RunState) -> None:
        try:
            self._forecasts[state.run_id] = self._compute_forecast(state)
        except Exception:
            logger.exception("forecast: _recalculate failed", extra={"run_id": state.run_id})

    def _compute_forecast(self, state: _RunState) -> PipelineForecast:
        dag = state.spec.dag
        order = topo_sort(dag.children)
        now_wall = self._clock.wall()
        now_mono = self._clock.now()

        # running_until: estimated wall-clock finish for each running task.
        running_until: dict[str, float] = {}
        for task_id, mono_start in state.running_since.items():
            est = self._estimator.estimate(task_id)
            elapsed = now_mono - mono_start
            remaining = heuristic_remaining(elapsed, est.duration, self._remaining_k)
            running_until[task_id] = now_wall + remaining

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

        return PipelineForecast(
            finish_at=sim_result.finish_at,
            cpm_finish_at=cpm_result.finish_at,
            critical_path=cp,
            bottleneck=bottleneck,
            confidence=confidence,
            preliminary=preliminary,
        )

    async def _maybe_save_snapshots(self, state: _RunState) -> None:
        """Save 6 forecast snapshots at the 25/50/75 % completion milestones."""
        progress = state.progress
        for milestone in _MILESTONES:
            if milestone in state.saved_milestones:
                continue
            if progress >= milestone:
                state.saved_milestones.add(milestone)
                now_wall = self._clock.wall()
                dag = state.spec.dag
                order = topo_sort(dag.children)
                now_mono = self._clock.now()
                running_until: dict[str, float] = {}
                for tid, mono_start in state.running_since.items():
                    est = self._estimator.estimate(tid)
                    elapsed = now_mono - mono_start
                    remaining = heuristic_remaining(elapsed, est.duration, self._remaining_k)
                    running_until[tid] = now_wall + remaining

                for strategy in _STRATEGIES:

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
                        running_until=running_until,
                    ).finish_at

                    sim_f = simulate(
                        dag.children,
                        dag.parents,
                        self._workers,
                        finished_at=state.finished_at,
                        running_until=running_until,
                        duration=dur,
                        priority=self._priority,
                        now=now_wall,
                    ).finish_at

                    for method, predicted in (("cpm", cpm_f), ("simulation", sim_f)):
                        await self._repo.save_forecast_snapshot(
                            pipeline_run_id=state.run_id,
                            taken_at=now_wall,
                            progress=milestone,
                            method=method,
                            strategy=strategy,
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
                )
            )
        elif result.action == "recovered":
            await self._bus.publish(
                SlaRecovered(
                    pipeline_run_id=state.run_id,
                    root_task=state.spec.root,
                )
            )

    def set_pipeline_deadline(self, pipeline_run_id: int, deadline: float | None) -> None:
        """Set the deadline for SLA tracking (called after the run record is created)."""
        state = self._run_states.get(pipeline_run_id)
        if state is not None:
            state.deadline = deadline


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
