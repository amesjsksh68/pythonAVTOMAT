"""Console notifier: alerts go to the log. For development and when no Telegram token
is configured."""

from __future__ import annotations

import logging

logger = logging.getLogger("taskflow.alerts")


class ConsoleNotifier:
    """``Notifier`` that logs each message at WARNING.

    WARNING rather than INFO: with no logging configured at all, Python still prints
    WARNING and above to stderr, so alerts are visible out of the box.
    """

    async def send(self, text: str) -> None:
        logger.warning("ALERT %s", text)
