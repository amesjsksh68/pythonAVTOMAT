"""Run status state machine.

One table instead of ``if`` checks scattered over the coordinator and the storage:
every status change goes through ``transition``, so an impossible change (a finished
run going back to RUNNING after a late event, say) fails loudly at the point where it
happens instead of corrupting history.
"""

from __future__ import annotations

from taskflow.core.errors import InvalidTransition
from taskflow.models import RunStatus

ALLOWED: dict[RunStatus, frozenset[RunStatus]] = {
    RunStatus.PENDING: frozenset({RunStatus.RUNNING, RunStatus.SKIPPED, RunStatus.CANCELLED}),
    RunStatus.RUNNING: frozenset({RunStatus.SUCCESS, RunStatus.RETRYING, RunStatus.FAILED}),
    RunStatus.RETRYING: frozenset({RunStatus.RUNNING, RunStatus.CANCELLED}),
    # Terminal: listed explicitly with no exits so that the table covers every status
    # and a forgotten new member is caught by a test instead of a KeyError at run time.
    RunStatus.SUCCESS: frozenset(),
    RunStatus.FAILED: frozenset(),
    RunStatus.SKIPPED: frozenset(),
    RunStatus.CANCELLED: frozenset(),
}

TERMINAL: frozenset[RunStatus] = frozenset(s for s, exits in ALLOWED.items() if not exits)


def can_transition(current: RunStatus, new: RunStatus) -> bool:
    """Whether ``current -> new`` is allowed. O(1)."""
    return new in ALLOWED[current]


def transition(current: RunStatus, new: RunStatus) -> RunStatus:
    """Return ``new`` if ``current -> new`` is allowed, else raise ``InvalidTransition``.

    Returning the new status lets callers write ``run.status = transition(run.status, X)``
    so the check cannot be skipped by accident.
    """
    if not can_transition(current, new):
        raise InvalidTransition(current, new)
    return new


def is_terminal(status: RunStatus) -> bool:
    """Whether no further transitions are possible from ``status``."""
    return status in TERMINAL
