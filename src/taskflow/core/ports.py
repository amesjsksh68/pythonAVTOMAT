"""Ports: the only way the core talks to the outside world.

The core depends on these Protocols, never on concrete adapters; implementations are
wired in ``main.py`` (dependency inversion). Structural typing means adapters do not
inherit from anything — a test fake only has to have the right methods.

"""

from __future__ import annotations

import asyncio
from dataclasses import dataclass
from typing import Protocol

from taskflow.models import PipelineRun, RunStatus, TaskDefinition, TaskRun


class Clock(Protocol):
    """Source of time for the core. Two scales, never mixed:

    - ``now()`` — *monotonic* seconds: for sleeping, timeouts and measuring durations
      inside the process. Values are meaningful only relative to each other and do
      not survive a restart, so they are never stored or shown.
    - ``wall()`` — UTC Unix seconds: for everything that is persisted, returned by
      the API or has to survive a restart (``started_at``, ``finished_at``, cron).
    """

    def now(self) -> float:
        """Monotonic time in seconds: sleep, timeouts, durations."""
        ...

    def wall(self) -> float:
        """Wall-clock UTC time in Unix seconds: storage, API, recovery."""
        ...

    async def sleep_until(self, t: float, wakeup: asyncio.Event) -> bool:
        """Sleep until monotonic time ``t`` or until ``wakeup`` is set, whichever comes first.

        Returns ``True`` if woken early by ``wakeup``, ``False`` if ``t`` was reached.
        If ``wakeup`` is already set, returns ``True`` immediately: callers rely on
        this to never miss a wake-up that happened before they started waiting.
        """
        ...


class RunRepository(Protocol):
    """Persistence of pipeline and task runs.

    Async because the real one (SQLite, stage 4) does I/O. Records are frozen pydantic
    models: the coordinator changes one with ``model_copy`` and saves the whole record.
    Ids are assigned by the repository, which is why creation returns the record.
    """

    async def create_pipeline_run(
        self, *, root_task: str, started_at: float, deadline_at: float | None
    ) -> tuple[PipelineRun, TaskRun]:
        """Create a RUNNING pipeline run and the PENDING run of its root, atomically.

        One transaction: a pipeline run without its root task run would never start
        and never finish.
        """
        ...

    async def create_task_run(
        self, *, pipeline_run_id: int, task_id: str, status: RunStatus, scheduled_at: float
    ) -> TaskRun:
        """Create a task run (PENDING when it became ready, or born SKIPPED/CANCELLED)."""
        ...

    async def save_task_run(self, run: TaskRun) -> None:
        """Overwrite the stored record with the same id."""
        ...

    async def save_pipeline_run(self, run: PipelineRun) -> None:
        """Overwrite the stored record with the same id."""
        ...

    async def get_pipeline_run(self, pipeline_run_id: int) -> PipelineRun | None: ...

    async def unfinished_pipeline_runs(self) -> list[PipelineRun]:
        """Pipeline runs still RUNNING (the process stopped mid-run), oldest first."""
        ...

    async def last_pipeline_started_at(self, root_task: str) -> float | None:
        """When the latest run of ``root_task`` started; ``None`` if it never ran."""
        ...

    async def pipeline_task_runs(self, pipeline_run_id: int) -> list[TaskRun]:
        """Task runs of one pipeline run, in creation order."""
        ...

    async def list_task_runs(
        self, *, task_id: str | None = None, status: RunStatus | None = None, limit: int = 50
    ) -> list[TaskRun]:
        """Task runs matching the filters, newest first."""
        ...

    async def task_duration_history(self, limit: int = 50) -> dict[str, list[float]]:
        """Last ``limit`` successful durations per task, oldest first.

        Used at startup to warm up ``DurationEstimator`` without re-running tasks.
        Only SUCCESS runs with a non-null ``duration_sec`` are included.
        """
        ...

    async def run_duration_history(self, limit: int = 50) -> list[dict[str, float]]:
        """Last ``limit`` complete successful pipeline runs, each as {task_id: duration}.

        Used at startup to warm up the Monte Carlo engine's bootstrap pool.
        Only SUCCESS pipeline runs where every task also succeeded are included.
        Oldest run first within the returned list.
        """
        ...

    async def save_forecast_snapshot(
        self,
        *,
        pipeline_run_id: int,
        taken_at: float,
        progress: float,
        method: str,
        strategy: str,
        predicted_finish_at: float,
    ) -> None:
        """Persist one forecast snapshot for accuracy measurement (PLAN.md 5.9.7)."""
        ...


@dataclass(frozen=True, slots=True)
class StoredTask:
    """A persisted definition and when it was first registered (wall seconds)."""

    definition: TaskDefinition
    created_at: float


class TaskRepository(Protocol):
    """Persistence of task definitions, so the registry can be rebuilt after a restart.

    The registry stays the authority on what is valid; the repository stores only what
    the registry has already accepted.
    """

    async def list_tasks(self) -> list[StoredTask]:
        """Every stored definition, sorted by id."""
        ...

    async def save_task(self, task: TaskDefinition, *, created_at: float) -> None:
        """Insert or replace by id. ``created_at`` is used only when inserting: a
        replaced definition keeps the moment it was first registered."""
        ...

    async def delete_task(self, task_id: str) -> None:
        """Delete by id; deleting a missing id is a no-op. Run history is kept."""
        ...


class Notifier(Protocol):
    """Delivers a text message where people will read it (console, Telegram).

    Knows *how* to send, never *when*: which events become messages is decided by the
    subscriber that uses it (``notify/alerts.py``).
    """

    async def send(self, text: str) -> None: ...
