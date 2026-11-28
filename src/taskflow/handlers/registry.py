"""Registry of task handlers: the only code a task can run.

Users pick a handler by name and pass params; they never supply code. Each handler
declares a pydantic model for its params, which serves twice:

* at registration — ``TaskDefinition`` validation checks params against it (422);
* at run time — ``HandlerSpec.__call__`` parses them again and hands the handler a
  typed object instead of a loose dict.

``HANDLERS`` is the one piece of global state the plan allows: handlers register
themselves at import time via ``@handler``, like routes in a web framework.
"""

from __future__ import annotations

from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from typing import Any

from pydantic import BaseModel, ValidationError

from taskflow.core.errors import PermanentError
from taskflow.models import HANDLERS_CONTEXT_KEY

type HandlerFn[P: BaseModel] = Callable[[P], Awaitable[object]]


@dataclass(frozen=True, slots=True)
class HandlerSpec[P: BaseModel]:
    """A registered handler: its name, params model and coroutine function.

    Callable as ``await spec(**params)`` — the shape the executor expects.
    """

    name: str
    params_model: type[P]
    fn: HandlerFn[P]

    async def __call__(self, **params: Any) -> object:
        try:
            parsed = self.params_model.model_validate(params)
        except ValidationError as exc:
            # Params were valid at registration, so this means the stored definition
            # and the handler drifted apart (e.g. after a deploy). Retrying the same
            # params cannot help.
            raise PermanentError(f"invalid params for handler {self.name!r}: {exc}") from exc
        return await self.fn(parsed)


HANDLERS: dict[str, HandlerSpec[Any]] = {}


def handler[P: BaseModel](
    name: str,
    params_model: type[P],
    *,
    registry: dict[str, HandlerSpec[Any]] | None = None,
) -> Callable[[HandlerFn[P]], HandlerFn[P]]:
    """Register the decorated coroutine function under ``name``.

    The function itself is returned unchanged, so it stays directly callable in tests.
    A duplicate name raises ``ValueError``: silently replacing a handler would change
    what existing tasks do. ``registry`` defaults to ``HANDLERS``; tests pass their own.
    """
    target = HANDLERS if registry is None else registry

    def register(fn: HandlerFn[P]) -> HandlerFn[P]:
        if name in target:
            raise ValueError(f"handler {name!r} is already registered")
        target[name] = HandlerSpec(name, params_model, fn)
        return fn

    return register


def validation_context(
    registry: dict[str, HandlerSpec[Any]] | None = None,
) -> dict[str, object]:
    """Context for ``TaskDefinition.model_validate(..., context=...)``."""
    return {HANDLERS_CONTEXT_KEY: HANDLERS if registry is None else registry}
