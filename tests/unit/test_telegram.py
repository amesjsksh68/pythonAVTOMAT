"""Telegram: the request, error classification, and the token never leaking.

aiogram is not mocked: only its HTTP session is. ``FakeTelegram`` answers with the JSON
Telegram would send, and aiogram's own ``check_response`` turns it into its exceptions,
so these tests check the mapping on the exceptions aiogram really raises.
"""

from __future__ import annotations

import json
from collections.abc import AsyncGenerator, Callable
from pathlib import Path
from typing import Any

import pytest
from aiogram import Bot
from aiogram.client.session.base import BaseSession
from aiogram.exceptions import TelegramNetworkError
from aiogram.methods import SendMessage, TelegramMethod
from pydantic import SecretStr, ValidationError

from taskflow.config import Settings
from taskflow.core.errors import PermanentError, TransientError
from taskflow.handlers.registry import HANDLERS
from taskflow.main import make_notifier
from taskflow.notify import telegram
from taskflow.notify.console import ConsoleNotifier
from taskflow.notify.telegram import MAX_TEXT, TelegramError, TelegramNotifier, send_message

TOKEN = "123:SECRET"

Answer = tuple[int, dict[str, Any]]
SENT: Answer = (
    200,
    {"ok": True, "result": {"message_id": 1, "date": 0, "chat": {"id": 42, "type": "private"}}},
)


def refusal(status: int, description: str, **parameters: Any) -> Answer:
    body: dict[str, Any] = {"ok": False, "error_code": status, "description": description}
    if parameters:
        body["parameters"] = parameters
    return status, body


class FakeTelegram(BaseSession):
    """Stands in for api.telegram.org: records methods, answers with ``respond``."""

    def __init__(self) -> None:
        super().__init__()
        self.bots: list[Bot] = []
        self.requests: list[SendMessage] = []
        self.closed = 0
        self.respond: Callable[[TelegramMethod[Any]], Answer] = lambda method: SENT

    async def make_request(
        self,
        bot: Bot,
        method: TelegramMethod[Any],
        timeout: int | None = None,  # noqa: ASYNC109 - aiogram's signature
    ) -> Any:
        assert isinstance(method, SendMessage)
        self.bots.append(bot)
        self.requests.append(method)
        status, body = self.respond(method)
        return self.check_response(bot, method, status, json.dumps(body)).result

    async def close(self) -> None:
        self.closed += 1

    def stream_content(self, *args: Any, **kwargs: Any) -> AsyncGenerator[bytes, None]:
        raise NotImplementedError  # file downloads: not used by taskflow


@pytest.fixture
def api(monkeypatch: pytest.MonkeyPatch) -> FakeTelegram:
    fake = FakeTelegram()
    monkeypatch.setattr(telegram, "make_bot", lambda token: Bot(token, session=fake))
    return fake


def sent(api: FakeTelegram) -> list[tuple[str, str]]:
    return [(str(m.chat_id), m.text) for m in api.requests]


async def test_send_message_calls_the_bot_api(api: FakeTelegram) -> None:
    await send_message(TOKEN, "42", "hello")

    [bot] = api.bots
    assert bot.token == TOKEN
    assert sent(api) == [("42", "hello")]
    # Plain text: in HTML mode an alert mentioning "<5 min" would be rejected.
    assert bot.default.parse_mode is None
    assert api.closed == 1  # the session does not outlive the call


async def test_long_text_is_cut_to_the_telegram_limit(api: FakeTelegram) -> None:
    await send_message(TOKEN, "42", "x" * (MAX_TEXT + 100))

    assert len(api.requests[0].text) == MAX_TEXT


@pytest.mark.parametrize(
    ("answer", "retryable"),
    [
        (refusal(429, "Too Many Requests: retry after 5", retry_after=5), True),
        (refusal(500, "Internal Server Error"), True),
        (refusal(502, "Bad Gateway"), True),
        (refusal(400, "Bad Request: chat not found"), False),
        (refusal(401, "Unauthorized"), False),
        (refusal(403, "Forbidden: bot was blocked by the user"), False),
    ],
    ids=lambda a: str(a[0]) if isinstance(a, tuple) else None,
)
async def test_errors_are_classified_without_the_token(
    api: FakeTelegram, answer: Answer, retryable: bool
) -> None:
    api.respond = lambda method: answer

    with pytest.raises(TelegramError) as caught:
        await send_message(TOKEN, "42", "hello")

    assert caught.value.retryable is retryable
    assert answer[1]["description"] in str(caught.value)
    assert "SECRET" not in str(caught.value)
    assert caught.value.__cause__ is None
    assert api.closed == 1


async def test_network_error_is_retryable_and_hides_the_url(api: FakeTelegram) -> None:
    def refuse(method: TelegramMethod[Any]) -> Answer:
        # What aiogram's aiohttp session raises: the message may contain the URL.
        url = f"https://api.telegram.org/bot{TOKEN}/sendMessage"
        raise TelegramNetworkError(method, f"ClientConnectorError: cannot reach {url}")

    api.respond = refuse

    with pytest.raises(TelegramError) as caught:
        await send_message(TOKEN, "42", "hello")

    assert caught.value.retryable
    assert "SECRET" not in str(caught.value)
    assert caught.value.__cause__ is None
    assert caught.value.__suppress_context__


async def test_malformed_token_is_permanent_and_not_echoed(api: FakeTelegram) -> None:
    with pytest.raises(TelegramError) as caught:
        await send_message("no-colon-SECRET", "42", "hello")

    assert not caught.value.retryable
    assert "SECRET" not in str(caught.value)
    assert api.requests == []


async def test_notifier_sends_to_its_chat(api: FakeTelegram) -> None:
    await TelegramNotifier(TOKEN, "42").send("alert")

    assert sent(api) == [("42", "alert")]


async def test_handler_without_a_token_logs_instead(
    api: FakeTelegram, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    monkeypatch.delenv(telegram.TOKEN_ENV, raising=False)

    result = await HANDLERS["send_telegram"](text="summary")

    assert result == {"delivered_to": "log"}
    assert api.requests == []
    assert "summary" in caplog.text


async def test_handler_with_a_token_sends(
    api: FakeTelegram, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv(telegram.TOKEN_ENV, TOKEN)
    monkeypatch.setenv(telegram.CHAT_ENV, "42")

    default_chat = await HANDLERS["send_telegram"](text="summary")
    other_chat = await HANDLERS["send_telegram"](text="summary", chat_id="7")

    assert default_chat == other_chat == {"delivered_to": "telegram"}
    assert [chat for chat, _ in sent(api)] == ["42", "7"]


@pytest.mark.parametrize(
    ("answer", "error"),
    [
        (refusal(503, "Service Unavailable"), TransientError),
        (refusal(403, "Forbidden: bot was kicked"), PermanentError),
    ],
    ids=["503", "403"],
)
async def test_handler_maps_telegram_errors(
    api: FakeTelegram,
    monkeypatch: pytest.MonkeyPatch,
    answer: Answer,
    error: type[Exception],
) -> None:
    monkeypatch.setenv(telegram.TOKEN_ENV, TOKEN)
    monkeypatch.setenv(telegram.CHAT_ENV, "42")
    api.respond = lambda method: answer

    with pytest.raises(error, match=answer[1]["description"]):
        await HANDLERS["send_telegram"](text="summary")


async def test_handler_needs_a_chat(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv(telegram.TOKEN_ENV, TOKEN)
    monkeypatch.delenv(telegram.CHAT_ENV, raising=False)

    with pytest.raises(PermanentError, match=telegram.CHAT_ENV):
        await HANDLERS["send_telegram"](text="summary")


async def test_handler_reads_the_token_from_dotenv(
    api: FakeTelegram, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    # The alerts get the token from Settings; the handler must see the same .env.
    (tmp_path / ".env").write_text(
        f"{telegram.TOKEN_ENV}={TOKEN}\n{telegram.CHAT_ENV}=42\n", encoding="utf-8"
    )
    monkeypatch.chdir(tmp_path)
    monkeypatch.setitem(Settings.model_config, "env_file", ".env")

    assert await HANDLERS["send_telegram"](text="summary") == {"delivered_to": "telegram"}
    assert sent(api) == [("42", "summary")]


def test_notifier_is_telegram_only_with_a_token() -> None:
    with_token = Settings(tg_token=SecretStr(TOKEN), tg_chat_id="42")

    assert isinstance(make_notifier(Settings()), ConsoleNotifier)
    assert isinstance(make_notifier(with_token), TelegramNotifier)
    assert "SECRET" not in repr(with_token)


def test_token_without_a_chat_fails_at_startup() -> None:
    with pytest.raises(ValidationError, match="TASKFLOW_TG_CHAT_ID"):
        Settings(tg_token=SecretStr(TOKEN))
