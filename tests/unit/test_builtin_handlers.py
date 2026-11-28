"""Built-in handlers: behaviour and error classification. No real network."""

import random
from collections.abc import Callable

import httpx
import pytest

from taskflow.core.errors import PermanentError, TransientError
from taskflow.handlers import builtin
from taskflow.handlers.registry import HANDLERS


def test_builtins_are_registered() -> None:
    assert {"sleep", "flaky", "http_get"} <= HANDLERS.keys()


async def test_sleep_completes() -> None:
    assert await HANDLERS["sleep"](seconds=0) is None


async def test_sleep_rejects_negative_seconds() -> None:
    with pytest.raises(PermanentError):
        await HANDLERS["sleep"](seconds=-1)


async def test_flaky_never_fails_with_p0() -> None:
    for _ in range(50):
        await HANDLERS["flaky"](p=0)


async def test_flaky_always_fails_with_p1() -> None:
    with pytest.raises(TransientError, match="flaky"):
        await HANDLERS["flaky"](p=1)


async def test_flaky_failure_rate_follows_p(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(builtin, "_rng", random.Random(0))
    failures = 0
    for _ in range(1000):
        try:
            await HANDLERS["flaky"](p=0.3)
        except TransientError:
            failures += 1

    assert 250 < failures < 350


def mock_http(
    monkeypatch: pytest.MonkeyPatch, respond: Callable[[httpx.Request], httpx.Response]
) -> None:
    def make_client(timeout: float) -> httpx.AsyncClient:
        return httpx.AsyncClient(transport=httpx.MockTransport(respond), timeout=timeout)

    monkeypatch.setattr(builtin, "_make_client", make_client)


async def test_http_get_success(monkeypatch: pytest.MonkeyPatch) -> None:
    seen: list[str] = []

    def respond(request: httpx.Request) -> httpx.Response:
        seen.append(str(request.url))
        return httpx.Response(200, content=b"hello")

    mock_http(monkeypatch, respond)

    result = await HANDLERS["http_get"](url="https://example.test/rates")

    assert result == {"status_code": 200, "bytes": 5}
    assert seen == ["https://example.test/rates"]


@pytest.mark.parametrize(
    ("status", "error"),
    [
        (500, TransientError),
        (503, TransientError),
        (429, TransientError),
        (404, PermanentError),
        (403, PermanentError),
        (400, PermanentError),
    ],
)
async def test_http_get_classifies_status(
    monkeypatch: pytest.MonkeyPatch, status: int, error: type[Exception]
) -> None:
    mock_http(monkeypatch, lambda request: httpx.Response(status))

    with pytest.raises(error, match=f"HTTP {status}"):
        await HANDLERS["http_get"](url="https://example.test/")


@pytest.mark.parametrize(
    "exc", [httpx.ConnectError("refused"), httpx.ReadTimeout("slow")], ids=type
)
async def test_http_get_network_errors_are_transient(
    monkeypatch: pytest.MonkeyPatch, exc: httpx.TransportError
) -> None:
    def respond(request: httpx.Request) -> httpx.Response:
        raise exc

    mock_http(monkeypatch, respond)

    with pytest.raises(TransientError, match=type(exc).__name__):
        await HANDLERS["http_get"](url="https://example.test/")


async def test_http_get_rejects_non_http_url() -> None:
    with pytest.raises(PermanentError, match="url"):
        await HANDLERS["http_get"](url="ftp://example.test/")
