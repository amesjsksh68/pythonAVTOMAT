"""Builders for test data."""

from __future__ import annotations

from collections.abc import Iterable
from typing import Any

from taskflow.handlers import builtin  # noqa: F401  (registers built-in handlers)
from taskflow.handlers.registry import validation_context
from taskflow.models import TaskDefinition

EVERY_HOUR: dict[str, str] = {"kind": "interval", "value": "3600"}


def define(
    task_id: str,
    depends_on: Iterable[str] = (),
    *,
    schedule: dict[str, str] | None = None,
    root: bool = False,
    handler: str = "sleep",
    params: dict[str, Any] | None = None,
    **fields: Any,
) -> TaskDefinition:
    """A valid definition; ``root=True`` gives it an hourly schedule."""
    if root and schedule is None:
        schedule = EVERY_HOUR
    data: dict[str, Any] = {
        "id": task_id,
        "handler": handler,
        "params": {"seconds": 0} if params is None else params,
        "depends_on": list(depends_on),
        "schedule": schedule,
        **fields,
    }
    return TaskDefinition.model_validate(data, context=validation_context())
