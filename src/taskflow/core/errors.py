"""Exceptions of the core.

Two separate families on purpose:

* ``TaskflowError`` — the core refuses an operation (bad transition, cycle, unknown
  task). The API maps these to HTTP codes by class; ``code`` and ``details()`` give the
  machine-readable body, so the API never parses messages.
* ``HandlerError`` — raised *by handlers* to tell the executor whether a failure is
  worth retrying. They never leave the executor: it turns them into ``RunFailed``.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, ClassVar

if TYPE_CHECKING:
    from taskflow.models import RunStatus


class TaskflowError(Exception):
    """Base class for errors the core reports to its callers."""

    code: ClassVar[str] = "error"
    """Stable machine-readable identifier, e.g. ``"cycle"``."""

    def details(self) -> dict[str, object]:
        """Extra structured fields for the client (``{"path": [...]}`` for a cycle)."""
        return {}


class InvalidTransition(TaskflowError):
    """A run status change that the state machine does not allow."""

    code = "invalid_transition"

    def __init__(self, current: RunStatus, new: RunStatus) -> None:
        super().__init__(f"invalid run status transition {current} -> {new}")
        self.current = current
        self.new = new


class CycleError(TaskflowError):
    """The dependency graph has a cycle. ``path`` walks it: ``["a", "b", "a"]``."""

    code = "cycle"

    def __init__(self, path: list[str]) -> None:
        super().__init__(f"dependency cycle: {' -> '.join(path)}")
        self.path = path

    def details(self) -> dict[str, object]:
        return {"path": self.path}


class TaskNotFound(TaskflowError):
    code = "task_not_found"

    def __init__(self, task_id: str) -> None:
        super().__init__(f"task {task_id!r} not found")
        self.task_id = task_id


class TaskAlreadyExists(TaskflowError):
    code = "task_exists"

    def __init__(self, task_id: str) -> None:
        super().__init__(f"task {task_id!r} already exists")
        self.task_id = task_id


class UnknownDependency(TaskflowError):
    """``depends_on`` names a task that is not registered."""

    code = "unknown_dependency"

    def __init__(self, task_id: str, missing: list[str]) -> None:
        super().__init__(f"task {task_id!r} depends on unknown task(s): {', '.join(missing)}")
        self.task_id = task_id
        self.missing = missing

    def details(self) -> dict[str, object]:
        return {"task_id": self.task_id, "missing": self.missing}


class PipelineRuleViolation(TaskflowError):
    """The graph breaks the pipeline rule: every task belongs to exactly one root."""

    code = "pipeline_rule"

    def __init__(self, task_id: str, reason: str) -> None:
        super().__init__(f"task {task_id!r}: {reason}")
        self.task_id = task_id
        self.reason = reason

    def details(self) -> dict[str, object]:
        return {"task_id": self.task_id}


class TaskHasDependents(TaskflowError):
    """Deleting the task would leave ``dependents`` pointing at nothing."""

    code = "has_dependents"

    def __init__(self, task_id: str, dependents: list[str]) -> None:
        super().__init__(f"task {task_id!r} is required by: {', '.join(dependents)}")
        self.task_id = task_id
        self.dependents = dependents

    def details(self) -> dict[str, object]:
        return {"dependents": self.dependents}


class NotARoot(TaskflowError):
    """A pipeline can only be started from its root (the task with a schedule)."""

    code = "not_root"

    def __init__(self, task_id: str, root: str) -> None:
        super().__init__(f"task {task_id!r} is not a pipeline root; its root is {root!r}")
        self.task_id = task_id
        self.root = root

    def details(self) -> dict[str, object]:
        return {"root": self.root}


class PipelineAlreadyRunning(TaskflowError):
    """Starting another run would exceed ``max_active_runs`` for this root."""

    code = "pipeline_running"

    def __init__(self, root: str) -> None:
        super().__init__(f"pipeline {root!r} already has the maximum number of active runs")
        self.root = root


class PipelineNotFound(TaskflowError):
    code = "pipeline_not_found"

    def __init__(self, pipeline_run_id: int) -> None:
        super().__init__(f"pipeline run {pipeline_run_id} not found")
        self.pipeline_run_id = pipeline_run_id


class PipelineAlreadyFinished(TaskflowError):
    """The run is over; there is nothing left to cancel."""

    code = "pipeline_finished"

    def __init__(self, pipeline_run_id: int, status: RunStatus) -> None:
        super().__init__(f"pipeline run {pipeline_run_id} already finished: {status}")
        self.pipeline_run_id = pipeline_run_id
        self.status = status

    def details(self) -> dict[str, object]:
        return {"status": str(self.status)}


class HandlerError(Exception):
    """Base class for failures a handler classifies itself."""


class TransientError(HandlerError):
    """Temporary failure (network blip, 503): retrying may help."""


class PermanentError(HandlerError):
    """Failure that retrying cannot fix (bad params, 404): fail the run at once."""
