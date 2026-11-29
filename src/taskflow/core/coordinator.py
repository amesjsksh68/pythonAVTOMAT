"""Coordinator: pipeline runs and the dispatcher of ready tasks.

Pipeline runs. Each run has its own ``PipelineState``: ``remaining[task]`` counts the
dependencies of ``task`` that have not succeeded yet. A success decrements the counters
of its children; a child reaching 0 becomes ready. The counters live in the run, not in
the task definition, so two runs of the same pipeline never see each other's progress.
A final failure marks the run failed and every descendant of the failed task SKIPPED;
branches that do not depend on it carry on (running tasks are never killed), and the
run still ends FAILED.

Dispatcher. Ready tasks of *all* runs go into one ``ReadyQueue`` ordered by the
injected ``priority`` policy. ``_dispatch()`` starts tasks while a slot is free::

    while busy < max_concurrent and the queue is not empty: pop and start

It runs whenever a task becomes ready and whenever a slot is freed, and it is
synchronous. Together that gives the invariant the tests check: at every ``await``
point, either all slots are busy or no task is ready (the dispatcher is
*work-conserving*). Why not an ``asyncio.Semaphore``: the order in which a semaphore
wakes its waiters is an implicit policy the forecast simulator could not replay; an
explicit heap with an explicit ``priority`` can be replayed exactly.

Concurrency discipline. Decisions are made on in-memory state synchronously, and only
then persisted (repository calls are ``await`` points). Everything that changes one
run and has to ``await`` the repository in the middle (handling an outcome) holds that
run's ``asyncio.Lock``, so the steps of two outcomes of the same run never interleave.
Different runs share nothing but the queue and the slot counter, which only change
synchronously.

Retries reuse the Scheduler instead of a mechanism of their own: a retryable failure
with attempts left becomes RETRYING and schedules the key ``retry:<task_run_id>`` at
``now + backoff``. When the key is due the task goes back into the ready queue like any
other ready task. While waiting for its backoff it holds no worker slot.

Cancelling a run cancels what waits (PENDING, RETRYING, not created yet) but lets
running attempts finish — the state machine has no RUNNING -> CANCELLED, and killing a
half-done side effect is worse than letting it complete. The run ends CANCELLED once
the last of them is done; their outcomes no longer start children or retries.

Schedule ticks use the same Scheduler with the root's ``task_id`` as the key (task ids
cannot contain ":", so they never collide with retry keys). The next tick is booked
*before* the run starts, so a slow start never delays the schedule; a tick that finds
the previous run still active is skipped (``max_active_runs``) and logged.

The coordinator awaits ``runner.execute(job)`` directly instead of reacting to the
executor's events: the outcome cannot be lost, and the slot is released in a
``finally`` even if the attempt is cancelled. Events stay for observers (storage,
forecaster, notifier).
"""

from __future__ import annotations

import asyncio
import heapq
import itertools
import logging
import random
from collections import Counter, deque
from collections.abc import Awaitable, Callable, Iterable
from dataclasses import dataclass, field
from typing import Protocol

from taskflow.core.errors import (
    NotARoot,
    PipelineAlreadyFinished,
    PipelineAlreadyRunning,
    PipelineNotFound,
    TaskNotFound,
)
from taskflow.core.events import (
    EventBus,
    PipelineFinished,
    RunFailed,
    RunRetryScheduled,
    RunSucceeded,
    TaskFailed,
)
from taskflow.core.executor import Job, Outcome
from taskflow.core.policies import Priority, fifo
from taskflow.core.ports import Clock, RunRepository, StoredTask, TaskRepository
from taskflow.core.registry import PipelineSpec, TaskRegistry
from taskflow.core.retry import backoff_delay, should_retry
from taskflow.core.states import is_terminal, transition
from taskflow.core.ticks import deadline_after, missed_ticks, next_tick
from taskflow.models import PipelineRun, RunStatus, TaskDefinition, TaskRun

logger = logging.getLogger(__name__)

DEFAULT_MAX_CONCURRENT = 4
DEFAULT_MAX_ACTIVE_RUNS = 1
RETRY_PREFIX = "retry:"
INTERRUPTED = "interrupted: the service stopped during this attempt"
MAX_CATCHUP = 10
"""At most this many missed ticks of a ``catchup`` root are run (PLAN.md 5.10)."""

_WAITING = frozenset({RunStatus.PENDING, RunStatus.RETRYING})
"""Statuses of a task run that may sit in the ready queue."""


class JobRunner(Protocol):
    """Runs one attempt and returns its outcome. ``Executor`` is the real one."""

    async def execute(self, job: Job) -> Outcome: ...


class Timer(Protocol):
    """Where retries (and schedule ticks) are booked. ``Scheduler`` is the real one;
    it calls back ``Coordinator.on_due(key)`` when a key is due."""

    def schedule(self, key: str, run_at: float) -> None: ...

    def schedule_many(self, items: Iterable[tuple[str, float]]) -> None: ...

    def cancel(self, key: str) -> bool: ...


@dataclass(order=True, slots=True)
class ReadyItem:
    """A task whose dependencies are done, waiting for a worker slot.

    Ordered by ``(priority, seq)`` only: ``seq`` is unique, so ties on the policy key
    fall back to readiness order and the id fields are never compared.
    """

    priority: float
    seq: int
    pipeline_run_id: int = field(compare=False)
    task_id: str = field(compare=False)


class ReadyQueue:
    """One global min-heap of ready tasks across all pipeline runs.

    Global, not one heap per run: the worker slots are shared, so "who runs next" is a
    single decision over every run. Per-run heaps would need a second policy to pick
    the run, which is exactly what ``priority`` already decides.

    Entries are never removed from the middle. When a run is cancelled its entries go
    stale and the dispatcher skips them on pop (lazy deletion, as in the Scheduler).

    Complexity: ``push`` / ``pop`` O(log n).
    """

    def __init__(self, priority: Priority = fifo) -> None:
        self._priority = priority
        self._heap: list[ReadyItem] = []
        self._seq = itertools.count()

    def __len__(self) -> int:
        return len(self._heap)

    def push(self, pipeline_run_id: int, task_id: str) -> ReadyItem:
        seq = next(self._seq)
        item = ReadyItem(self._priority(task_id, seq), seq, pipeline_run_id, task_id)
        heapq.heappush(self._heap, item)
        return item

    def pop(self) -> ReadyItem:
        """Remove and return the item with the smallest key; ``IndexError`` if empty."""
        return heapq.heappop(self._heap)


@dataclass(slots=True, kw_only=True)
class PipelineState:
    """In-memory state of one active pipeline run.

    ``remaining``, ``done``, ``running`` and ``failed`` are the fields of PLAN.md 5.5;
    the rest is what the coordinator needs to act without asking the repository.
    """

    run_id: int
    remaining: dict[str, int]
    """task_id -> dependencies not yet SUCCESS."""
    done: set[str] = field(default_factory=set)
    """Tasks in a terminal status. The run is over when this covers every task."""
    running: dict[str, float] = field(default_factory=dict)
    """task_id -> monotonic start of the current attempt (for the forecast)."""
    failed: bool = False
    cancelled: bool = False
    record: PipelineRun
    spec: PipelineSpec
    runs: dict[str, TaskRun] = field(default_factory=dict)
    """Latest version of every task run created so far."""
    lock: asyncio.Lock = field(default_factory=asyncio.Lock)


class Coordinator:
    """Starts pipeline runs, moves tasks through them and dispatches ready tasks.

    Complexity: starting a run O(V) for its counters; a finished task O(deg · log n)
    (each newly ready child is one heap push); a final failure O(V + E) for the BFS
    over descendants.
    """

    def __init__(
        self,
        *,
        registry: TaskRegistry,
        repo: RunRepository,
        tasks: TaskRepository,
        runner: JobRunner,
        timer: Timer,
        bus: EventBus,
        clock: Clock,
        rng: random.Random,
        priority: Priority = fifo,
        max_concurrent: int = DEFAULT_MAX_CONCURRENT,
        max_active_runs: int = DEFAULT_MAX_ACTIVE_RUNS,
    ) -> None:
        if max_concurrent < 1 or max_active_runs < 1:
            raise ValueError("max_concurrent and max_active_runs must be >= 1")
        self._registry = registry
        self._repo = repo
        self._tasks = tasks
        # Serialises task changes: each one is "change the registry, then persist, undo
        # on failure", and an undo must not wipe out a change made in between.
        self._task_lock = asyncio.Lock()
        self._runner = runner
        self._timer = timer
        self._bus = bus
        self._clock = clock
        self._rng = rng
        self._max_concurrent = max_concurrent
        self._max_active_runs = max_active_runs
        self._ready = ReadyQueue(priority)
        self._busy = 0
        self._pipelines: dict[int, PipelineState] = {}
        self._active_by_root: Counter[str] = Counter()
        self._retries: dict[str, tuple[int, str]] = {}
        """Booked retry key -> (pipeline_run_id, task_id)."""
        self._tick_wall: dict[str, float] = {}
        """Root -> wall time of its booked tick (the grid interval ticks stay on)."""
        self._backlog: dict[str, deque[float]] = {}
        """Root -> wall times of ticks waiting to run, oldest first (``catchup``)."""
        # The loop holds tasks weakly; keep attempts alive until they finish.
        self._attempts: set[asyncio.Task[None]] = set()
        self._closing = False

    @property
    def max_concurrent(self) -> int:
        return self._max_concurrent

    @property
    def busy(self) -> int:
        """Worker slots taken by running attempts."""
        return self._busy

    @property
    def ready_count(self) -> int:
        """Entries in the ready queue (stale ones of cancelled runs included)."""
        return len(self._ready)

    def active_pipeline(self, pipeline_run_id: int) -> PipelineState | None:
        """State of a run that has not finished yet."""
        return self._pipelines.get(pipeline_run_id)

    async def add_task(self, task: TaskDefinition) -> None:
        """Register and persist ``task``; book its first tick if it is a root."""
        await self._change_task(
            task.id,
            lambda: self._registry.add(task),
            lambda: self._tasks.save_task(task, created_at=self._clock.wall()),
        )

    async def replace_task(self, task: TaskDefinition) -> None:
        """Replace and persist a definition; its ticks are re-planned from now."""
        await self._change_task(
            task.id,
            lambda: self._registry.replace(task),
            lambda: self._tasks.save_task(task, created_at=self._clock.wall()),
        )

    async def remove_task(self, task_id: str) -> None:
        """Delete a task and its booked tick. Active runs keep their snapshot."""
        await self._change_task(
            task_id,
            lambda: self._registry.remove(task_id),
            lambda: self._tasks.delete_task(task_id),
        )

    def next_tick_at(self, task_id: str) -> float | None:
        """Wall time of the booked tick of a root, if any."""
        return self._tick_wall.get(task_id)

    async def start_pipeline(self, root: str, *, scheduled_for: float | None = None) -> PipelineRun:
        """Start a run of the pipeline rooted at ``root``.

        ``scheduled_for`` is the wall time of the tick this run is for (``None`` for a
        manual trigger). The deadline is counted from it, so a catch-up run of the
        09:00 tick started at 12:00 is due at 09:30 — late already, which is the truth.

        ``TaskNotFound`` / ``NotARoot`` from the registry; ``PipelineAlreadyRunning``
        if ``root`` already has ``max_active_runs`` unfinished runs.
        """
        spec = self._registry.pipeline(root)
        if self._active_by_root[root] >= self._max_active_runs:
            raise PipelineAlreadyRunning(root)
        # Reserved before the await below: two triggers in the same loop iteration
        # would otherwise both pass the check while the first is still being created.
        self._active_by_root[root] += 1
        started_at = self._clock.wall()
        try:
            record, root_run = await self._repo.create_pipeline_run(
                root_task=root,
                started_at=started_at,
                deadline_at=_deadline(
                    spec.tasks[root], started_at if scheduled_for is None else scheduled_for
                ),
            )
        except BaseException:
            self._release_root(root)
            raise

        state = PipelineState(
            run_id=record.id,
            remaining={task: len(spec.dag.parents[task]) for task in spec.tasks},
            record=record,
            spec=spec,
            runs={root: root_run},
        )
        self._pipelines[record.id] = state
        logger.info("pipeline started", extra={"run_id": record.id, "task_id": root})
        self._enqueue(state, root)
        return record

    async def cancel_pipeline(self, pipeline_run_id: int) -> PipelineRun:
        """Cancel an active run. Idempotent while the run is still finishing.

        ``PipelineNotFound`` for an unknown id, ``PipelineAlreadyFinished`` for a run
        that is over. Returns the record (still RUNNING if attempts are in flight).
        """
        state = self._pipelines.get(pipeline_run_id)
        if state is None:
            record = await self._repo.get_pipeline_run(pipeline_run_id)
            if record is None:
                raise PipelineNotFound(pipeline_run_id)
            raise PipelineAlreadyFinished(pipeline_run_id, record.status)
        async with state.lock:
            if state.run_id not in self._pipelines:  # finished while we waited
                raise PipelineAlreadyFinished(pipeline_run_id, state.record.status)
            if not state.cancelled:
                logger.info("pipeline cancelled", extra={"run_id": state.run_id})
                state.cancelled = True
                await self._cancel_waiting(state)
                await self._maybe_finish(state)
        return state.record

    async def on_due(self, key: str) -> None:
        """Scheduler callback: a booked key is due."""
        if key.startswith(RETRY_PREFIX):
            self._on_retry_due(key)
        else:
            await self._on_tick(key)

    async def aclose(self) -> None:
        """Stop dispatching and cancel running attempts (service shutdown)."""
        self._closing = True
        attempts = list(self._attempts)
        for task in attempts:
            task.cancel()
        await asyncio.gather(*attempts, return_exceptions=True)

    async def recover(self) -> None:
        """Rebuild the in-memory state from storage on startup (PLAN.md 5.10).

        1. Load the stored definitions into the registry and validate the graph.
        2. Attempts that were RUNNING when the process died become RETRYING if they
           have attempts left, FAILED otherwise.
        3. Rebuild the ``PipelineState`` of every unfinished run and put its ready
           tasks into the dispatcher's queue.
        4. Book the next tick of every root, all at once (one ``heapify``); queue the
           missed ticks of ``catchup`` roots and start them in order.

        Call once, before the scheduler loop and the API start: nothing else may touch
        the coordinator while it runs.
        """
        stored = await self._tasks.list_tasks()
        self._registry.load(s.definition for s in stored)
        for record in await self._repo.unfinished_pipeline_runs():
            await self._resume(record)
        await self._book_startup_ticks(stored)
        for root in sorted(self._backlog):
            await self._drain_backlog(root)

    # -- recovery ---------------------------------------------------------------------

    async def _resume(self, record: PipelineRun) -> None:
        """Rebuild one unfinished run from its task runs and carry it on.

        The run continues on the *current* definitions: the snapshot it started with
        lived in memory only. If its root is gone or no longer a root, it cannot go on
        and is closed as CANCELLED.

        Facts recovered from the stored statuses alone:

        * any CANCELLED task means the run was being cancelled (cancelling is the only
          way a task becomes CANCELLED), so ``cancelled`` is restored without a column;
        * any FAILED task means the run failed;
        * a task that waited for its backoff (RETRYING) is ready at once: its retry
          moment lived in the Scheduler's memory, and waiting again from zero would only
          delay it.
        """
        runs = {run.task_id: run for run in await self._repo.pipeline_task_runs(record.id)}
        try:
            spec = self._registry.pipeline(record.root_task)
        except (TaskNotFound, NotARoot):
            await self._abandon(record, runs)
            return

        cancelled = any(run.status is RunStatus.CANCELLED for run in runs.values())
        for task_id, run in sorted(runs.items()):
            if run.status is RunStatus.RUNNING:
                task = spec.tasks.get(task_id)
                retry = task is not None and not cancelled and run.attempt < task.retry.max_attempts
                runs[task_id] = await self._interrupt(run, retry=retry)

        mine = {task_id: run for task_id, run in runs.items() if task_id in spec.tasks}
        state = PipelineState(
            run_id=record.id,
            remaining={
                task: sum(
                    p not in mine or mine[p].status is not RunStatus.SUCCESS
                    for p in spec.dag.parents[task]
                )
                for task in spec.tasks
            },
            done={task_id for task_id, run in mine.items() if is_terminal(run.status)},
            failed=any(run.status is RunStatus.FAILED for run in mine.values()),
            cancelled=cancelled,
            record=record,
            spec=spec,
            runs=mine,
        )
        self._pipelines[record.id] = state
        self._active_by_root[spec.root] += 1
        logger.info("pipeline resumed", extra={"run_id": record.id, "task_id": spec.root})
        async with state.lock:
            await self._close_gaps(state)
            await self._maybe_finish(state)

    async def _close_gaps(self, state: PipelineState) -> None:
        """Finish what the dead process decided but did not get to write, then enqueue.

        The coordinator writes a status first and the consequences after (children
        PENDING, descendants SKIPPED), so a crash in between leaves gaps: a success
        whose ready child has no run, a failure whose descendants were not skipped.
        """
        if state.cancelled:
            await self._cancel_waiting(state)
            return
        for task_id, run in sorted(state.runs.items()):
            if run.status is RunStatus.FAILED:
                await self._skip_descendants(state, task_id)
        for task_id in sorted(state.spec.tasks):
            if task_id not in state.runs and state.remaining[task_id] == 0:
                state.runs[task_id] = await self._repo.create_task_run(
                    pipeline_run_id=state.run_id,
                    task_id=task_id,
                    status=RunStatus.PENDING,
                    scheduled_at=self._clock.wall(),
                )
        # Creation order approximates the order in which they became ready.
        waiting = sorted(
            (r for r in state.runs.values() if r.status in _WAITING), key=lambda r: r.id
        )
        self._enqueue(state, *(run.task_id for run in waiting))

    async def _interrupt(self, run: TaskRun, *, retry: bool) -> TaskRun:
        """Close an attempt the dead process never finished (RUNNING in storage)."""
        status = RunStatus.RETRYING if retry else RunStatus.FAILED
        run = run.model_copy(
            update={
                "status": transition(run.status, status),
                "finished_at": self._clock.wall(),
                "error": INTERRUPTED,
            }
        )
        await self._repo.save_task_run(run)
        logger.warning(
            "attempt interrupted by a restart: %s",
            status,
            extra={"run_id": run.pipeline_run_id, "task_id": run.task_id, "attempt": run.attempt},
        )
        return run

    async def _abandon(self, record: PipelineRun, runs: dict[str, TaskRun]) -> None:
        """Close a run whose pipeline no longer exists: nothing can carry it on."""
        for run in runs.values():
            if run.status is RunStatus.RUNNING:
                await self._interrupt(run, retry=False)
            elif run.status in _WAITING:
                status = transition(run.status, RunStatus.CANCELLED)
                await self._repo.save_task_run(
                    run.model_copy(update={"status": status, "finished_at": self._clock.wall()})
                )
        finished_at = self._clock.wall()
        await self._repo.save_pipeline_run(
            record.model_copy(update={"status": RunStatus.CANCELLED, "finished_at": finished_at})
        )
        logger.warning(
            "pipeline abandoned: its root is gone",
            extra={"run_id": record.id, "task_id": record.root_task},
        )
        await self._bus.publish(
            PipelineFinished(
                pipeline_run_id=record.id,
                root_task=record.root_task,
                status=RunStatus.CANCELLED,
                finished_at=finished_at,
            )
        )

    async def _change_task(
        self, task_id: str, change: Callable[[], None], persist: Callable[[], Awaitable[None]]
    ) -> None:
        """Validate in the registry first, then persist; undo the registry on failure.

        The registry is the judge of validity (cycles, pipeline rule), so it goes first
        and a refused change never reaches the database. If writing fails, the registry
        returns to its snapshot, so memory and storage never disagree. Ticks follow only
        a change that is both valid and stored.
        """
        async with self._task_lock:
            before = self._registry.snapshot()
            change()
            try:
                await persist()
            except BaseException:
                self._registry.restore(before)
                raise
            self._sync_ticks(task_id)

    # -- ticks ------------------------------------------------------------------------

    def _sync_ticks(self, task_id: str) -> None:
        """Make the booked tick of ``task_id`` match its current definition."""
        task = self._registry.find(task_id)
        if task is None or task.schedule is None or not task.enabled:
            self._timer.cancel(task_id)
            self._tick_wall.pop(task_id, None)
            self._backlog.pop(task_id, None)
            return
        self._plan_tick(task, previous=None)

    def _plan_tick(self, task: TaskDefinition, previous: float | None) -> None:
        assert task.schedule is not None
        now_wall = self._clock.wall()
        tick = next_tick(task.schedule, after=now_wall, previous=previous)
        if tick is None:
            self._timer.cancel(task.id)
            self._tick_wall.pop(task.id, None)
            logger.info("no more ticks", extra={"task_id": task.id})
            return
        self._tick_wall[task.id] = tick
        # Wall target -> monotonic deadline, at the last moment (see core/ticks.py).
        self._timer.schedule(task.id, self._clock.now() + (tick - now_wall))

    async def _on_tick(self, task_id: str) -> None:
        previous = self._tick_wall.pop(task_id, None)
        task = self._registry.find(task_id)
        if task is None or task.schedule is None or not task.enabled:
            return  # deleted or disabled after the tick was booked
        self._plan_tick(task, previous)
        tick = self._clock.wall() if previous is None else previous
        backlog = self._backlog.get(task_id)
        if backlog:
            # Catch-up runs are still queued: this tick waits behind them, in order.
            backlog.append(tick)
            await self._drain_backlog(task_id)
            return
        try:
            await self.start_pipeline(task_id, scheduled_for=tick)
        except PipelineAlreadyRunning:
            logger.info("tick skipped: previous run still active", extra={"task_id": task_id})

    async def _book_startup_ticks(self, stored: list[StoredTask]) -> None:
        """Plan every root's ticks from the last moment it is known to have fired.

        That moment (the *anchor*) is the start of its latest run, or its registration
        if it never ran. It keeps interval roots on their grid across a restart, tells
        whether a ``once`` root already fired, and bounds what was missed while the
        service was down: ticks in ``(anchor, now]``.

        * ``catchup=False`` — missed ticks are dropped; the next tick is the first
          one after now.
        * ``catchup=True`` — the latest ``MAX_CATCHUP`` missed ticks are queued and run
          one after another (as ``max_active_runs`` allows), oldest first.

        Runs are not marked as "tick" or "manual" in storage, so a manual trigger
        moves the anchor too: an interval grid continues from the trigger after a
        restart (while running, only ticks move it), and a tick is counted as done
        if a manual run started after it — the work was done anyway.
        """
        now_wall, now = self._clock.wall(), self._clock.now()
        bookings: list[tuple[str, float]] = []
        for entry in stored:
            task = entry.definition
            if task.schedule is None or not task.enabled:
                continue
            last_start = await self._repo.last_pipeline_started_at(task.id)
            anchor = entry.created_at if last_start is None else max(last_start, entry.created_at)
            if task.catchup:
                missed = missed_ticks(
                    task.schedule, since=anchor, until=now_wall, limit=MAX_CATCHUP
                )
                if missed:
                    self._backlog[task.id] = deque(missed, maxlen=MAX_CATCHUP)
                    logger.info(
                        "catching up %d missed tick(s)", len(missed), extra={"task_id": task.id}
                    )
            tick = next_tick(task.schedule, after=now_wall, previous=anchor)
            if tick is not None:
                self._tick_wall[task.id] = tick
                bookings.append((task.id, now + (tick - now_wall)))
        self._timer.schedule_many(bookings)

    async def _drain_backlog(self, root: str) -> None:
        """Start queued catch-up ticks of ``root`` while ``max_active_runs`` allows.

        Called after startup and whenever a run of ``root`` finishes. Safe to call
        twice at once: ``start_pipeline`` reserves its slot before its first ``await``.
        A queue never outlives its root: deleting the root, disabling it or removing
        its schedule drops the queue in ``_sync_ticks``.
        """
        backlog = self._backlog.get(root)
        while backlog and self._active_by_root[root] < self._max_active_runs:
            await self.start_pipeline(root, scheduled_for=backlog.popleft())
        if not backlog:
            self._backlog.pop(root, None)

    # -- dispatcher -------------------------------------------------------------------

    def _enqueue(self, state: PipelineState, *task_ids: str) -> None:
        """Push tasks that became ready together, then dispatch once.

        Together matters for any policy but ``fifo``: the dispatcher must choose among
        all of them, exactly as the simulator does when one completion readies several
        tasks. Pushing and dispatching one by one would start the first pushed task in
        a free slot before its higher-priority siblings are even in the queue.
        """
        for task_id in task_ids:
            self._ready.push(state.run_id, task_id)
        self._dispatch()

    def _dispatch(self) -> None:
        """Start ready tasks while a slot is free.

        Synchronous on purpose: no other coroutine can run between the check and the
        start, so none can observe a free slot next to a non-empty queue.
        """
        while not self._closing and self._busy < self._max_concurrent and self._ready:
            item = self._ready.pop()
            state = self._pipelines.get(item.pipeline_run_id)
            if state is None or not self._is_waiting(state, item.task_id):
                continue  # stale entry of a cancelled or finished run
            self._busy += 1
            run = self._mark_running(state, item.task_id)
            task = asyncio.create_task(
                self._run_attempt(state, run), name=f"attempt:{run.id}#{run.attempt}"
            )
            self._attempts.add(task)
            task.add_done_callback(self._on_attempt_done)

    @staticmethod
    def _is_waiting(state: PipelineState, task_id: str) -> bool:
        run = state.runs.get(task_id)
        return run is not None and run.status in _WAITING

    def _mark_running(self, state: PipelineState, task_id: str) -> TaskRun:
        # In memory, in the same synchronous step as taking the slot: from here on
        # nobody may treat this task as waiting (a cancel must not touch it).
        run = state.runs[task_id]
        run = run.model_copy(
            update={
                "status": transition(run.status, RunStatus.RUNNING),
                "attempt": run.attempt + 1,
                "started_at": self._clock.wall(),
                "finished_at": None,
                "duration_sec": None,
                "error": None,
            }
        )
        state.runs[task_id] = run
        state.running[task_id] = self._clock.now()
        return run

    async def _run_attempt(self, state: PipelineState, run: TaskRun) -> None:
        task = state.spec.tasks[run.task_id]
        try:
            await self._repo.save_task_run(run)
            outcome = await self._runner.execute(
                Job(
                    run_id=run.id,
                    pipeline_run_id=state.run_id,
                    task_id=run.task_id,
                    attempt=run.attempt,
                    handler=task.handler,
                    params=task.params,
                    timeout=task.timeout,
                )
            )
        finally:
            # Release and refill at once, before handling the outcome (which awaits
            # the repository): the freed slot must not idle while others are ready.
            self._busy -= 1
            state.running.pop(run.task_id, None)
            self._dispatch()
        async with state.lock:
            if isinstance(outcome, RunSucceeded):
                await self._on_success(state, outcome)
            else:
                await self._on_failure(state, outcome)
            await self._maybe_finish(state)

    def _on_attempt_done(self, task: asyncio.Task[None]) -> None:
        self._attempts.discard(task)
        if task.cancelled():
            return
        exc = task.exception()
        if exc is not None:
            logger.error("attempt task crashed: %s", task.get_name(), exc_info=exc)

    # -- outcomes ---------------------------------------------------------------------

    async def _on_success(self, state: PipelineState, outcome: RunSucceeded) -> None:
        run = self._finish(state, outcome.task_id, RunStatus.SUCCESS, duration=outcome.duration)
        await self._repo.save_task_run(run)
        if state.cancelled:
            return  # children were already cancelled
        # Sorted: siblings that become ready together get deterministic readiness seqs.
        ready: list[str] = []
        for child in sorted(state.spec.dag.children[outcome.task_id]):
            state.remaining[child] -= 1
            if state.remaining[child] == 0:
                state.runs[child] = await self._repo.create_task_run(
                    pipeline_run_id=state.run_id,
                    task_id=child,
                    status=RunStatus.PENDING,
                    scheduled_at=self._clock.wall(),
                )
                ready.append(child)
        # All at once, after the awaits: enqueueing each child as soon as its run exists
        # would hand a free slot to the first sibling before the policy saw the others.
        self._enqueue(state, *ready)

    async def _on_failure(self, state: PipelineState, outcome: RunFailed) -> None:
        policy = state.spec.tasks[outcome.task_id].retry
        attempt = state.runs[outcome.task_id].attempt
        if not state.cancelled and should_retry(policy, attempt, retryable=outcome.retryable):
            # attempt is 1-based and counts the one that just failed; backoff_delay
            # takes the 0-based number of the retry: the first retry is number 0.
            await self._book_retry(state, outcome, backoff_delay(policy, attempt - 1, self._rng))
            return
        run = self._finish(
            state,
            outcome.task_id,
            RunStatus.FAILED,
            duration=outcome.duration,
            error=outcome.error,
        )
        state.failed = True
        await self._repo.save_task_run(run)
        skipped = await self._skip_descendants(state, outcome.task_id)
        await self._bus.publish(
            TaskFailed(
                run_id=run.id,
                pipeline_run_id=state.run_id,
                task_id=run.task_id,
                attempt=run.attempt,
                error=outcome.error,
                skipped=tuple(skipped),
            )
        )

    async def _book_retry(self, state: PipelineState, outcome: RunFailed, delay: float) -> None:
        run = self._finish(
            state,
            outcome.task_id,
            RunStatus.RETRYING,
            duration=outcome.duration,
            error=outcome.error,
        )
        key = f"{RETRY_PREFIX}{run.id}"
        self._retries[key] = (state.run_id, run.task_id)
        # Monotonic for the timer, wall for the event: the event is persisted/shown.
        self._timer.schedule(key, self._clock.now() + delay)
        await self._repo.save_task_run(run)
        await self._bus.publish(
            RunRetryScheduled(
                run_id=run.id,
                pipeline_run_id=state.run_id,
                task_id=run.task_id,
                attempt=run.attempt + 1,
                retry_at=self._clock.wall() + delay,
            )
        )

    def _on_retry_due(self, key: str) -> None:
        target = self._retries.pop(key, None)
        if target is None:
            return  # cancelled meanwhile
        pipeline_run_id, task_id = target
        state = self._pipelines.get(pipeline_run_id)
        if state is not None and self._is_waiting(state, task_id):
            self._enqueue(state, task_id)

    def _finish(
        self,
        state: PipelineState,
        task_id: str,
        status: RunStatus,
        *,
        duration: float | None = None,
        error: str | None = None,
    ) -> TaskRun:
        """End the current attempt of ``task_id`` with ``status`` (in memory)."""
        run = state.runs[task_id]
        run = run.model_copy(
            update={
                "status": transition(run.status, status),
                "finished_at": self._clock.wall(),
                "duration_sec": duration,
                "error": error,
            }
        )
        state.runs[task_id] = run
        if status is not RunStatus.RETRYING:
            state.done.add(task_id)
        return run

    async def _skip_descendants(self, state: PipelineState, task_id: str) -> list[str]:
        """Mark every descendant of ``task_id`` that has no run yet SKIPPED; return them.

        A descendant can already have a run only if another failed parent skipped it
        first (C failed, then B, in the diamond): it is left as it is.
        """
        to_skip = sorted(d for d in state.spec.dag.descendants(task_id) if d not in state.runs)
        state.done.update(to_skip)
        now = self._clock.wall()
        for descendant in to_skip:
            state.runs[descendant] = await self._repo.create_task_run(
                pipeline_run_id=state.run_id,
                task_id=descendant,
                status=RunStatus.SKIPPED,
                scheduled_at=now,
            )
        return to_skip

    async def _cancel_waiting(self, state: PipelineState) -> None:
        """CANCELLED for every task that is not running and not finished yet.

        Queue entries of cancelled tasks are left in the heap; ``_dispatch`` skips
        them because their status is no longer waiting (lazy deletion).
        """
        cancelled: list[TaskRun] = []
        for task_id in sorted(state.runs):
            run = state.runs[task_id]
            if run.status not in _WAITING:
                continue
            if run.status is RunStatus.RETRYING:
                key = f"{RETRY_PREFIX}{run.id}"
                self._timer.cancel(key)
                self._retries.pop(key, None)
            cancelled.append(
                self._finish(
                    state,
                    task_id,
                    RunStatus.CANCELLED,
                    duration=run.duration_sec,
                    error=run.error,
                )
            )
        never_created = sorted(t for t in state.spec.tasks if t not in state.runs)
        state.done.update(never_created)
        # All decisions above are synchronous; persisting comes after.
        for run in cancelled:
            await self._repo.save_task_run(run)
        now = self._clock.wall()
        for task_id in never_created:
            state.runs[task_id] = await self._repo.create_task_run(
                pipeline_run_id=state.run_id,
                task_id=task_id,
                status=RunStatus.CANCELLED,
                scheduled_at=now,
            )

    async def _maybe_finish(self, state: PipelineState) -> None:
        if len(state.done) < len(state.spec.tasks) or state.run_id not in self._pipelines:
            return
        # Removed before any await, so a concurrent caller cannot finish it twice.
        del self._pipelines[state.run_id]
        self._release_root(state.spec.root)
        if state.cancelled:
            status = RunStatus.CANCELLED
        elif state.failed:
            status = RunStatus.FAILED
        else:
            status = RunStatus.SUCCESS
        finished_at = self._clock.wall()
        state.record = state.record.model_copy(
            update={"status": status, "finished_at": finished_at}
        )
        await self._repo.save_pipeline_run(state.record)
        log_fields = {"run_id": state.run_id, "task_id": state.spec.root}
        logger.info("pipeline finished: %s", status, extra=log_fields)
        await self._bus.publish(
            PipelineFinished(
                pipeline_run_id=state.run_id,
                root_task=state.spec.root,
                status=status,
                finished_at=finished_at,
            )
        )
        await self._drain_backlog(state.spec.root)

    def _release_root(self, root: str) -> None:
        self._active_by_root[root] -= 1
        if self._active_by_root[root] <= 0:
            del self._active_by_root[root]


def _deadline(root: TaskDefinition, started_at: float) -> float | None:
    if root.deadline is None or root.schedule is None:
        return None
    return deadline_after(root.deadline, root.schedule.timezone, started_at)
