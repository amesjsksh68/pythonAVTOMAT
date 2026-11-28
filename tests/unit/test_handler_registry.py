"""Handler registry: registration, duplicates, params parsing, validation context."""

from typing import Any

import pytest
from pydantic import BaseModel, ValidationError

from taskflow.core.errors import HandlerError, PermanentError, TransientError
from taskflow.handlers.registry import HandlerSpec, handler, validation_context
from taskflow.models import TaskDefinition


class EchoParams(BaseModel):
    text: str
    times: int = 1


@pytest.fixture
def registry() -> dict[str, HandlerSpec[Any]]:
    return {}


async def test_decorator_registers_and_returns_function_unchanged(
    registry: dict[str, HandlerSpec[Any]],
) -> None:
    async def echo(params: EchoParams) -> str:
        return params.text * params.times

    decorated = handler("echo", EchoParams, registry=registry)(echo)

    assert decorated is echo
    spec = registry["echo"]
    assert (spec.name, spec.params_model, spec.fn) == ("echo", EchoParams, echo)


async def test_spec_parses_params_and_calls_handler(
    registry: dict[str, HandlerSpec[Any]],
) -> None:
    @handler("echo", EchoParams, registry=registry)
    async def echo(params: EchoParams) -> str:
        return params.text * params.times

    assert await registry["echo"](text="ab", times=2) == "abab"
    assert await registry["echo"](text="x") == "x"


async def test_bad_params_at_run_time_are_permanent(
    registry: dict[str, HandlerSpec[Any]],
) -> None:
    called = False

    @handler("echo", EchoParams, registry=registry)
    async def echo(params: EchoParams) -> None:
        nonlocal called
        called = True

    with pytest.raises(PermanentError, match="invalid params for handler 'echo'") as info:
        await registry["echo"](times="many")

    assert isinstance(info.value.__cause__, ValidationError)
    assert not called


def test_duplicate_name_is_rejected(registry: dict[str, HandlerSpec[Any]]) -> None:
    async def first(params: EchoParams) -> None: ...
    async def second(params: EchoParams) -> None: ...

    handler("echo", EchoParams, registry=registry)(first)
    with pytest.raises(ValueError, match="'echo' is already registered"):
        handler("echo", EchoParams, registry=registry)(second)

    assert registry["echo"].fn is first


def test_validation_context_plugs_registry_into_task_validation(
    registry: dict[str, HandlerSpec[Any]],
) -> None:
    @handler("echo", EchoParams, registry=registry)
    async def echo(params: EchoParams) -> None: ...

    context = validation_context(registry)
    ok = TaskDefinition.model_validate(
        {"id": "say_hi", "handler": "echo", "params": {"text": "hi"}}, context=context
    )
    assert ok.handler == "echo"

    with pytest.raises(ValidationError, match="text"):
        TaskDefinition.model_validate(
            {"id": "say_hi", "handler": "echo", "params": {}}, context=context
        )


def test_handler_errors_share_a_base_class() -> None:
    assert issubclass(TransientError, HandlerError)
    assert issubclass(PermanentError, HandlerError)
    assert not issubclass(PermanentError, TransientError)
