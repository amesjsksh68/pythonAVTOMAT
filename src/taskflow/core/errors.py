"""Exceptions of the core.

Two separate families on purpose:

* ``TaskflowError`` — the core refuses an operation (bad transition, later: cycle,
  unknown task). The API maps these to HTTP codes.
* ``HandlerError`` — raised *by handlers* to tell the executor whether a failure is
  worth retrying. They never leave the executor: it turns them into ``RunFailed``.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from taskflow.models import RunStatus


class TaskflowError(Exception):
    """Base class for errors the core reports to its callers."""


class InvalidTransition(TaskflowError):
    """A run status change that the state machine does not allow."""

    def __init__(self, current: RunStatus, new: RunStatus) -> None:
        super().__init__(f"invalid run status transition {current} -> {new}")
        self.current = current
        self.new = new


class HandlerError(Exception):
    """Base class for failures a handler classifies itself."""


class TransientError(HandlerError):
    """Temporary failure (network blip, 503): retrying may help."""


class PermanentError(HandlerError):
    """Failure that retrying cannot fix (bad params, 404): fail the run at once."""
