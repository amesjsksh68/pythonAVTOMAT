"""Run status state machine: the table from PLAN.md 5.2, checked exhaustively."""

import itertools

import pytest

from taskflow.core.errors import InvalidTransition, TaskflowError
from taskflow.core.states import ALLOWED, TERMINAL, can_transition, is_terminal, transition
from taskflow.models import RunStatus as S

# Written out independently of ALLOWED: the test must catch a wrong table, so it
# cannot derive its expectations from the table itself.
EXPECTED = {
    (S.PENDING, S.RUNNING),
    (S.PENDING, S.SKIPPED),
    (S.PENDING, S.CANCELLED),
    (S.RUNNING, S.SUCCESS),
    (S.RUNNING, S.RETRYING),
    (S.RUNNING, S.FAILED),
    (S.RETRYING, S.RUNNING),
    (S.RETRYING, S.CANCELLED),
}
ALL_PAIRS = set(itertools.product(S, repeat=2))
FORBIDDEN = sorted(ALL_PAIRS - EXPECTED)


@pytest.mark.parametrize(("current", "new"), sorted(EXPECTED))
def test_allowed_transitions_return_new_status(current: S, new: S) -> None:
    assert can_transition(current, new)
    assert transition(current, new) is new


@pytest.mark.parametrize(("current", "new"), FORBIDDEN)
def test_every_forbidden_transition_raises(current: S, new: S) -> None:
    assert not can_transition(current, new)
    with pytest.raises(InvalidTransition) as info:
        transition(current, new)

    assert (info.value.current, info.value.new) == (current, new)
    assert f"{current} -> {new}" in str(info.value)


def test_forbidden_count_covers_all_pairs() -> None:
    # 7 statuses -> 49 pairs, 8 allowed; self-transitions are among the forbidden ones.
    assert len(FORBIDDEN) == 49 - 8
    assert all((s, s) in set(FORBIDDEN) for s in S)


def test_table_covers_every_status() -> None:
    assert set(ALLOWED) == set(S)


def test_terminal_statuses() -> None:
    assert {S.SUCCESS, S.FAILED, S.SKIPPED, S.CANCELLED} == TERMINAL
    assert all(is_terminal(s) == (s in TERMINAL) for s in S)


def test_invalid_transition_is_a_core_error() -> None:
    # The API maps TaskflowError subclasses to HTTP codes.
    assert issubclass(InvalidTransition, TaskflowError)
