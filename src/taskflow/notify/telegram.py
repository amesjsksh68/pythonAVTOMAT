"""Telegram Bot API: one ``sendMessage`` call, used by the notifier and a handler.

The token is part of the URL (``/bot<token>/sendMessage``), so it must never reach a
log or an error message: errors here carry the status code only, and ``main.py`` keeps
httpx's own request logging (which prints URLs at INFO) at WARNING.
"""

from __future__ import annotations

import httpx

API_URL = "https://api.telegram.org"
TOKEN_ENV = "TASKFLOW_TG_TOKEN"
CHAT_ENV = "TASKFLOW_TG_CHAT_ID"
DEFAULT_TIMEOUT = 10.0
MAX_TEXT = 4096
"""Telegram rejects longer messages; longer text is cut rather than lost entirely."""


class TelegramError(Exception):
    """Sending failed. ``retryable``: the network or Telegram itself (429, 5xx), not
    the request; another attempt may succeed."""

    def __init__(self, message: str, *, retryable: bool) -> None:
        super().__init__(message)
        self.retryable = retryable


def make_client(timeout: float = DEFAULT_TIMEOUT) -> httpx.AsyncClient:
    """Factory, so tests can substitute a client with ``httpx.MockTransport``."""
    return httpx.AsyncClient(base_url=API_URL, timeout=timeout)


async def send_message(token: str, chat_id: str, text: str) -> None:
    """POST ``sendMessage``; ``TelegramError`` with the status, never the URL."""
    try:
        async with make_client() as client:
            response = await client.post(
                f"/bot{token}/sendMessage", json={"chat_id": chat_id, "text": text[:MAX_TEXT]}
            )
    except httpx.TransportError as exc:
        # str(exc) of some transport errors includes the URL, hence the type alone, and
        # "from None" so the traceback does not chain the original (URL and all).
        raise TelegramError(f"telegram unreachable: {type(exc).__name__}", retryable=True) from None
    status = response.status_code
    if status == httpx.codes.TOO_MANY_REQUESTS or status >= httpx.codes.INTERNAL_SERVER_ERROR:
        raise TelegramError(f"telegram answered HTTP {status}", retryable=True)
    if status >= httpx.codes.BAD_REQUEST:
        # 400 bad chat id, 401 bad token, 403 bot blocked: the same request fails again.
        raise TelegramError(f"telegram refused the message: HTTP {status}", retryable=False)


class TelegramNotifier:
    """``Notifier`` that sends each alert to one chat."""

    def __init__(self, token: str, chat_id: str) -> None:
        self._token = token
        self._chat_id = chat_id

    async def send(self, text: str) -> None:
        await send_message(self._token, self._chat_id, text)
