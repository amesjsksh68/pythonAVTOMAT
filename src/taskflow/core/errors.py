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


class HandlerError(Exception):
    """Base class for failures a handler classifies itself."""


class TransientError(HandlerError):
    """Temporary failure (network blip, 503): retrying may help."""


class PermanentError(HandlerError):
    """Failure that retrying cannot fix (bad params, 404): fail the run at once."""
