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


def test_sleep_duration_is_exact_by_default() -> None:
    params = builtin.SleepParams(seconds=2.5)
    rng = random.Random(0)
    assert all(builtin.sample_duration(params, rng) == 2.5 for _ in range(100))


def test_sleep_jitter_stays_within_bounds() -> None:
    params = builtin.SleepParams(seconds=10, jitter=0.2)
    rng = random.Random(0)
    durations = [builtin.sample_duration(params, rng) for _ in range(1000)]

    assert all(8 <= d <= 12 for d in durations)
    assert max(durations) - min(durations) > 3  # noise actually spreads the values


def test_sleep_outliers_follow_probability_and_factor() -> None:
    params = builtin.SleepParams(seconds=10, outlier_p=0.1, outlier_factor=4)
    rng = random.Random(0)
    durations = [builtin.sample_duration(params, rng) for _ in range(1000)]

    assert set(durations) == {10, 40}
    assert 70 < durations.count(40) < 130


def test_sleep_duration_is_reproducible_with_seed() -> None:
    params = builtin.SleepParams(seconds=10, jitter=0.5, outlier_p=0.2)
    first = [builtin.sample_duration(params, random.Random(42)) for _ in range(3)]
    second = [builtin.sample_duration(params, random.Random(42)) for _ in range(3)]
    assert first == second


@pytest.mark.parametrize(
    "params",
    [{"jitter": 1.5}, {"jitter": -0.1}, {"outlier_p": 2}, {"outlier_factor": 0.5}],
)
async def test_sleep_rejects_invalid_randomness(params: dict[str, float]) -> None:
    with pytest.raises(PermanentError):
        await HANDLERS["sleep"](seconds=1, **params)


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
