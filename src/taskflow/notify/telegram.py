"""Telegram via aiogram: one ``sendMessage`` call, used by the notifier and a handler.

aiogram does the HTTP, the JSON and the decoding of Telegram's answers into typed
exceptions; this module only maps those onto "retry may help" or "it will not".

The bot token is part of every request URL (``/bot<token>/sendMessage``), so it must
never reach a log or an error message: errors here carry the exception type and the
description Telegram sent, never the text of a network error (aiohttp puts the URL in
it), and they are raised ``from None`` so the traceback does not chain the original.
"""

from __future__ import annotations

from aiogram import Bot
from aiogram.client.session.aiohttp import AiohttpSession
from aiogram.exceptions import (
    TelegramAPIError,
    TelegramNetworkError,
    TelegramRetryAfter,
    TelegramServerError,
)
from aiogram.utils.token import TokenValidationError

TOKEN_ENV = "TASKFLOW_TG_TOKEN"
CHAT_ENV = "TASKFLOW_TG_CHAT_ID"
DEFAULT_TIMEOUT = 10.0
MAX_TEXT = 4096
"""Telegram rejects longer messages; longer text is cut rather than lost entirely."""

_RETRYABLE = (TelegramNetworkError, TelegramRetryAfter, TelegramServerError)
"""The network, flood control (429) or Telegram itself (5xx): not the request's fault."""


class TelegramError(Exception):
    """Sending failed. ``retryable``: the network or Telegram itself (429, 5xx), not
    the request; another attempt may succeed."""

    def __init__(self, message: str, *, retryable: bool) -> None:
        super().__init__(message)
        self.retryable = retryable


def make_bot(token: str) -> Bot:
    """Factory, so tests can give the bot a fake session instead of the network.

    Raises ``TokenValidationError`` for a token that is not ``<digits>:<secret>``.
    """
    return Bot(token, session=AiohttpSession(timeout=DEFAULT_TIMEOUT))


async def send_message(token: str, chat_id: str, text: str) -> None:
    """``sendMessage`` as plain text; ``TelegramError`` without the token on failure."""
    try:
        bot = make_bot(token)
    except TokenValidationError:
        raise TelegramError("telegram token is malformed", retryable=False) from None
    try:
        async with bot:  # closes the HTTP session on the way out
            await bot.send_message(chat_id=chat_id, text=text[:MAX_TEXT])
    except TelegramNetworkError as exc:
        raise TelegramError(f"telegram unreachable: {type(exc).__name__}", retryable=True) from None
    except TelegramAPIError as exc:
        # str(exc) is Telegram's own description ("Bad Request: chat not found"): no URL.
        # 400 bad chat id, 401 bad token, 403 bot blocked: the same request fails again.
        retryable = isinstance(exc, _RETRYABLE)
        verb = "failed" if retryable else "refused the message"
        raise TelegramError(
            f"telegram {verb}: {type(exc).__name__}: {exc.message}", retryable=retryable
        ) from None


class TelegramNotifier:
    """``Notifier`` that sends each alert to one chat."""

    def __init__(self, token: str, chat_id: str) -> None:
        self._token = token
        self._chat_id = chat_id

    async def send(self, text: str) -> None:
        await send_message(self._token, self._chat_id, text)
