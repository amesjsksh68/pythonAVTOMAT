"""Telegram: the request, error classification, and the token never leaking."""

from __future__ import annotations

import json
from collections.abc import Callable
from pathlib import Path

import httpx
import pytest
from pydantic import SecretStr, ValidationError

from taskflow.config import Settings
from taskflow.core.errors import PermanentError, TransientError
from taskflow.handlers.registry import HANDLERS
from taskflow.main import make_notifier
from taskflow.notify import telegram
from taskflow.notify.console import ConsoleNotifier
from taskflow.notify.telegram import MAX_TEXT, TelegramError, TelegramNotifier, send_message

TOKEN = "123:SECRET"


class FakeApi:
    """Stands in for api.telegram.org: records requests, answers with ``respond``."""

    def __init__(self) -> None:
        self.requests: list[httpx.Request] = []
        self.respond: Callable[[httpx.Request], httpx.Response] = lambda r: httpx.Response(200)

    def handle(self, request: httpx.Request) -> httpx.Response:
        self.requests.append(request)
        return self.respond(request)


@pytest.fixture
def api(monkeypatch: pytest.MonkeyPatch) -> FakeApi:
    fake = FakeApi()

    def make_client(timeout: float = telegram.DEFAULT_TIMEOUT) -> httpx.AsyncClient:
        transport = httpx.MockTransport(fake.handle)
        return httpx.AsyncClient(base_url=telegram.API_URL, transport=transport, timeout=timeout)

    monkeypatch.setattr(telegram, "make_client", make_client)
    return fake


async def test_send_message_posts_to_the_bot_api(api: FakeApi) -> None:
    await send_message(TOKEN, "42", "hello")

    [request] = api.requests
    assert request.method == "POST"
    assert str(request.url) == f"https://api.telegram.org/bot{TOKEN}/sendMessage"
    assert json.loads(request.content) == {"chat_id": "42", "text": "hello"}


async def test_long_text_is_cut_to_the_telegram_limit(api: FakeApi) -> None:
    await send_message(TOKEN, "42", "x" * (MAX_TEXT + 100))

    assert len(json.loads(api.requests[0].content)["text"]) == MAX_TEXT


@pytest.mark.parametrize(
    ("status", "retryable"), [(429, True), (500, True), (502, True), (400, False), (401, False)]
)
async def test_errors_are_classified_without_the_token(
    api: FakeApi, status: int, retryable: bool
) -> None:
    api.respond = lambda request: httpx.Response(status)

    with pytest.raises(TelegramError) as caught:
        await send_message(TOKEN, "42", "hello")

    assert caught.value.retryable is retryable
    assert str(status) in str(caught.value)
    assert "SECRET" not in str(caught.value)


async def test_network_error_is_retryable_and_hides_the_url(
    api: FakeApi,
) -> None:
    def refuse(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError(f"cannot reach {request.url}")

    api.respond = refuse

    with pytest.raises(TelegramError) as caught:
        await send_message(TOKEN, "42", "hello")

    assert caught.value.retryable
    assert "SECRET" not in str(caught.value)
    assert caught.value.__cause__ is None
    assert caught.value.__suppress_context__


async def test_notifier_sends_to_its_chat(api: FakeApi) -> None:
    await TelegramNotifier(TOKEN, "42").send("alert")

    assert json.loads(api.requests[0].content) == {"chat_id": "42", "text": "alert"}


async def test_handler_without_a_token_logs_instead(
    api: FakeApi, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    monkeypatch.delenv(telegram.TOKEN_ENV, raising=False)

    result = await HANDLERS["send_telegram"](text="summary")

    assert result == {"delivered_to": "log"}
    assert api.requests == []
    assert "summary" in caplog.text


async def test_handler_with_a_token_sends(api: FakeApi, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv(telegram.TOKEN_ENV, TOKEN)
    monkeypatch.setenv(telegram.CHAT_ENV, "42")

    default_chat = await HANDLERS["send_telegram"](text="summary")
    other_chat = await HANDLERS["send_telegram"](text="summary", chat_id="7")

    assert default_chat == other_chat == {"delivered_to": "telegram"}
    assert [json.loads(r.content)["chat_id"] for r in api.requests] == ["42", "7"]


@pytest.mark.parametrize(("status", "error"), [(503, TransientError), (403, PermanentError)])
async def test_handler_maps_telegram_errors(
    api: FakeApi,
    monkeypatch: pytest.MonkeyPatch,
    status: int,
    error: type[Exception],
) -> None:
    monkeypatch.setenv(telegram.TOKEN_ENV, TOKEN)
    monkeypatch.setenv(telegram.CHAT_ENV, "42")
    api.respond = lambda request: httpx.Response(status)

    with pytest.raises(error, match=str(status)):
        await HANDLERS["send_telegram"](text="summary")


async def test_handler_needs_a_chat(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv(telegram.TOKEN_ENV, TOKEN)
    monkeypatch.delenv(telegram.CHAT_ENV, raising=False)

    with pytest.raises(PermanentError, match=telegram.CHAT_ENV):
        await HANDLERS["send_telegram"](text="summary")


async def test_handler_reads_the_token_from_dotenv(
    api: FakeApi, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    # The alerts get the token from Settings; the handler must see the same .env.
    (tmp_path / ".env").write_text(
        f"{telegram.TOKEN_ENV}={TOKEN}\n{telegram.CHAT_ENV}=42\n", encoding="utf-8"
    )
    monkeypatch.chdir(tmp_path)
    monkeypatch.setitem(Settings.model_config, "env_file", ".env")

    assert await HANDLERS["send_telegram"](text="summary") == {"delivered_to": "telegram"}
    assert json.loads(api.requests[0].content)["chat_id"] == "42"


def test_notifier_is_telegram_only_with_a_token() -> None:
    with_token = Settings(tg_token=SecretStr(TOKEN), tg_chat_id="42")

    assert isinstance(make_notifier(Settings()), ConsoleNotifier)
    assert isinstance(make_notifier(with_token), TelegramNotifier)
    assert "SECRET" not in repr(with_token)


def test_token_without_a_chat_fails_at_startup() -> None:
    with pytest.raises(ValidationError, match="TASKFLOW_TG_CHAT_ID"):
        Settings(tg_token=SecretStr(TOKEN))
