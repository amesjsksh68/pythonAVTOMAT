"""Validation rules of the shared pydantic models."""

from typing import Any

import pytest
from pydantic import BaseModel, Field, ValidationError

from taskflow.models import RetryPolicy, RunStatus, Schedule, TaskDefinition


class _SleepParams(BaseModel):
    seconds: float = Field(ge=0)


class _Info:
    """Minimal ``HandlerInfo``: the registry's real class is not needed here."""

    def __init__(self, params_model: type[BaseModel]) -> None:
        self.params_model = params_model


CONTEXT = {"handlers": {"sleep": _Info(_SleepParams)}}


def task(**overrides: Any) -> TaskDefinition:
    data: dict[str, Any] = {"id": "fetch_rates", "handler": "sleep", "params": {"seconds": 1}}
    data.update(overrides)
    return TaskDefinition.model_validate(data, context=CONTEXT)


def test_defaults_follow_the_plan() -> None:
    definition = task()

    assert definition.retry == RetryPolicy(max_attempts=3, base_delay=5.0, max_delay=300.0)
    assert definition.timeout == 60.0
    assert definition.schedule is None
    assert definition.depends_on == []
    assert definition.enabled
    assert not definition.catchup


def test_mutable_defaults_are_not_shared() -> None:
    assert task().depends_on is not task().depends_on


@pytest.mark.parametrize("task_id", ["a", "Fetch", "1abc", "with-dash", "a" * 65])
def test_rejects_bad_ids(task_id: str) -> None:
    with pytest.raises(ValidationError, match="id"):
        task(id=task_id)


def test_accepts_longest_id() -> None:
    assert task(id="a" * 64).id == "a" * 64


def test_unknown_handler_is_a_validation_error() -> None:
    with pytest.raises(ValidationError, match=r"unknown handler 'nope' \(known: sleep\)"):
        task(handler="nope")


def test_params_are_checked_against_handler_model() -> None:
    with pytest.raises(ValidationError, match=r"invalid params for handler 'sleep': seconds"):
        task(params={"seconds": -1})


def test_validation_without_handler_context_is_a_programming_error() -> None:
    with pytest.raises(RuntimeError, match="context"):
        TaskDefinition.model_validate({"id": "fetch_rates", "handler": "sleep"})


def test_unknown_fields_are_rejected() -> None:
    with pytest.raises(ValidationError, match="timout"):
        task(timout=5)


def test_definition_is_immutable() -> None:
    with pytest.raises(ValidationError, match="frozen"):
        task().timeout = 1.0  # type: ignore[misc]


@pytest.mark.parametrize("deadline", ["09:30", "00:00", "23:59"])
def test_accepts_deadlines(deadline: str) -> None:
    assert task(deadline=deadline).deadline == deadline


@pytest.mark.parametrize("deadline", ["9:30", "24:00", "09:60", "09:30:00"])
def test_rejects_bad_deadlines(deadline: str) -> None:
    with pytest.raises(ValidationError, match="deadline"):
        task(deadline=deadline)


def test_retry_cap_must_not_be_below_base() -> None:
    with pytest.raises(ValidationError, match="max_delay must be >= base_delay"):
        RetryPolicy(base_delay=10, max_delay=5)
    assert RetryPolicy(base_delay=10, max_delay=10).max_delay == 10


@pytest.mark.parametrize("attempts", [0, 11])
def test_retry_attempts_are_bounded(attempts: int) -> None:
    with pytest.raises(ValidationError, match="max_attempts"):
        RetryPolicy(max_attempts=attempts)


@pytest.mark.parametrize(
    ("kind", "value"),
    [
        ("once", "2026-12-01T09:00:00+03:00"),
        ("once", "2026-12-01T09:00:00"),
        ("interval", "30"),
        ("interval", "0.5"),
        ("cron", "0 9 * * *"),
    ],
)
def test_accepts_valid_schedules(kind: str, value: str) -> None:
    assert Schedule.model_validate({"kind": kind, "value": value}).value == value


@pytest.mark.parametrize(
    ("kind", "value"),
    [
        ("once", "tomorrow"),
        ("interval", "soon"),
        ("interval", "0"),
        ("interval", "-5"),
        ("interval", "nan"),
        ("interval", "inf"),
        ("cron", "0 9 * *"),
        ("cron", "0 25 * * *"),
        ("cron", "0 0 30 2 *"),
        ("weekly", "1"),
    ],
)
def test_rejects_invalid_schedules(kind: str, value: str) -> None:
    with pytest.raises(ValidationError):
        Schedule.model_validate({"kind": kind, "value": value})


def test_schedule_timezone_must_exist() -> None:
    assert Schedule(kind="interval", value="5", timezone="Europe/Moscow").timezone
    with pytest.raises(ValidationError, match="unknown timezone"):
        Schedule(kind="interval", value="5", timezone="Mars/Olympus")


def test_run_status_values_are_their_names() -> None:
    # Stored as TEXT in the database: renaming a member must not change stored values.
    assert all(status.value == status.name for status in RunStatus)
