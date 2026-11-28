"""Exceptions of the core.

``TaskflowError`` — the core refuses an operation (bad transition, later: cycle,
unknown task). The API maps these to HTTP codes.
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
