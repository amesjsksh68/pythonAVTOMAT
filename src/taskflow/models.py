"""Pydantic models shared by the API, the storage and the core.

This module must stay free of adapter imports (handlers, storage, API): the core imports
it, and anything imported here becomes a transitive dependency of the core, which
import-linter forbids. That is why the "handler exists" check does not import the
handler registry but receives it through the pydantic validation context, see
``TaskDefinition``.
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from datetime import datetime
from enum import StrEnum
from typing import Any, Literal, Protocol, Self
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    ValidationError,
    ValidationInfo,
    field_validator,
    model_validator,
)

# The cron parser is pure (no imports of its own), so the model can use the same code
# that will compute the ticks: an expression accepted here is one the scheduler can run.
from taskflow.core.cron import parse as parse_cron

HANDLERS_CONTEXT_KEY = "handlers"
"""Key of the validation context holding ``Mapping[str, HandlerInfo]``."""


class RunStatus(StrEnum):
    """Status of one task run. Allowed transitions live in ``core/states.py``."""

    PENDING = "PENDING"
    RUNNING = "RUNNING"
    RETRYING = "RETRYING"
    SUCCESS = "SUCCESS"
    FAILED = "FAILED"
    SKIPPED = "SKIPPED"
    CANCELLED = "CANCELLED"


class HandlerInfo(Protocol):
    """What task validation needs to know about a registered handler.

    A Protocol rather than the registry's own class: models must not import handlers.
    """

    @property
    def params_model(self) -> type[BaseModel]: ...


class _Model(BaseModel):
    # forbid: a typo in a field name ("timout") must be a 422, not a silently
    # ignored key that leaves the default in place.
    # frozen: definitions are values; changes go through model_copy, so the registry
    # can validate a modified copy before swapping it in.
    model_config = ConfigDict(extra="forbid", frozen=True)


class Schedule(_Model):
    """When a root task fires: once at a moment, every N seconds, or by cron."""

    kind: Literal["once", "interval", "cron"]
    value: str
    timezone: str = "UTC"

    @field_validator("timezone")
    @classmethod
    def _known_timezone(cls, tz: str) -> str:
        try:
            ZoneInfo(tz)
        except (ZoneInfoNotFoundError, ValueError) as exc:
            raise ValueError(f"unknown timezone {tz!r}") from exc
        return tz

    @model_validator(mode="after")
    def _value_matches_kind(self) -> Self:
        if self.kind == "once":
            try:
                datetime.fromisoformat(self.value)
            except ValueError as exc:
                raise ValueError(f"'once' needs an ISO 8601 datetime, got {self.value!r}") from exc
        elif self.kind == "interval":
            try:
                seconds = float(self.value)
            except ValueError as exc:
                raise ValueError(f"'interval' needs seconds, got {self.value!r}") from exc
            # float() accepts "nan" and "inf"; neither is a usable interval.
            if not (math.isfinite(seconds) and seconds > 0):
                raise ValueError(f"'interval' must be a positive number, got {self.value!r}")
        else:
            # CronError is a ValueError: bad fields and impossible dates such as
            # "0 0 30 2 *" become a validation error (422) at registration.
            parse_cron(self.value)
        return self


class RetryPolicy(_Model):
    """How many times to run a task and how long to back off between attempts."""

    max_attempts: int = Field(default=3, ge=1, le=10)
    base_delay: float = Field(default=5.0, gt=0)
    max_delay: float = Field(default=300.0, gt=0)

    @model_validator(mode="after")
    def _cap_not_below_base(self) -> Self:
        if self.max_delay < self.base_delay:
            raise ValueError("max_delay must be >= base_delay")
        return self


class TaskDefinition(_Model):
    """What to run and when. One execution of it is a TaskRun — a separate entity.

    Must be validated with the handler registry in the context::

        TaskDefinition.model_validate(data, context={"handlers": HANDLERS})

    Validating without it raises ``RuntimeError`` instead of silently skipping the
    check: an unchecked handler name would only blow up at run time, hours later.
    """

    id: str = Field(pattern=r"^[a-z][a-z0-9_]{1,63}$")
    handler: str
    params: dict[str, Any] = Field(default_factory=dict)
    schedule: Schedule | None = None
    depends_on: list[str] = Field(default_factory=list)
    retry: RetryPolicy = Field(default_factory=RetryPolicy)
    timeout: float = Field(default=60.0, gt=0)
    deadline: str | None = Field(default=None, pattern=r"^([01]\d|2[0-3]):[0-5]\d$")
    catchup: bool = False
    enabled: bool = True

    @field_validator("handler")
    @classmethod
    def _handler_registered(cls, name: str, info: ValidationInfo) -> str:
        handlers = _handlers_from(info)
        if name not in handlers:
            known = ", ".join(sorted(handlers)) or "none"
            raise ValueError(f"unknown handler {name!r} (known: {known})")
        return name

    @model_validator(mode="after")
    def _params_match_handler(self, info: ValidationInfo) -> Self:
        # Runs only if every field, ``handler`` included, validated successfully.
        params_model = _handlers_from(info)[self.handler].params_model
        try:
            params_model.model_validate(self.params)
        except ValidationError as exc:
            raise ValueError(
                f"invalid params for handler {self.handler!r}: {_summarize(exc)}"
            ) from exc
        return self


class PipelineRun(_Model):
    """One run of a pipeline (a root and everything that depends on it).

    ``*_at`` are wall-clock UTC Unix seconds. ``status`` is RUNNING until the last task
    is terminal, then SUCCESS, FAILED or CANCELLED. It does not go through the task
    state machine: a pipeline has no PENDING or RETRYING of its own.
    """

    id: int
    root_task: str
    status: RunStatus
    started_at: float
    finished_at: float | None = None
    deadline_at: float | None = None


class TaskRun(_Model):
    """One task within one pipeline run, across all its attempts.

    One record per task rather than per attempt: RETRYING is a status of this record,
    and ``attempt`` counts the attempts started so far (0 while PENDING). ``started_at``,
    ``finished_at``, ``duration_sec`` and ``error`` describe the latest attempt.
    ``duration_sec`` is measured on the monotonic clock, so it is not
    ``finished_at - started_at`` when the wall clock jumped.
    """

    id: int
    pipeline_run_id: int
    task_id: str
    status: RunStatus
    attempt: int = 0
    scheduled_at: float
    started_at: float | None = None
    finished_at: float | None = None
    duration_sec: float | None = None
    error: str | None = None


def _handlers_from(info: ValidationInfo) -> Mapping[str, HandlerInfo]:
    context = info.context
    if not isinstance(context, Mapping) or HANDLERS_CONTEXT_KEY not in context:
        # Not a ValueError on purpose: pydantic would turn that into an ordinary
        # validation error (a 422 for the client), while this is a programming error.
        raise RuntimeError(
            "TaskDefinition must be validated with "
            f"context={{{HANDLERS_CONTEXT_KEY!r}: <handler registry>}}"
        )
    handlers: Mapping[str, HandlerInfo] = context[HANDLERS_CONTEXT_KEY]
    return handlers


def _summarize(exc: ValidationError) -> str:
    return "; ".join(
        f"{'.'.join(map(str, err['loc'])) or '<root>'}: {err['msg']}" for err in exc.errors()
    )
