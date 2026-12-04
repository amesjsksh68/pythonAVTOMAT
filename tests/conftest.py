"""Fixtures shared by every test."""

from __future__ import annotations

import pytest

from taskflow.config import Settings


@pytest.fixture(autouse=True)
def _hermetic_settings(monkeypatch: pytest.MonkeyPatch) -> None:
    """Settings from the developer's shell must not leak into tests.

    * A service built with default settings must not create ./taskflow.db.
      ``:memory:`` is still real SQLite, just without a file; tests that care about
      the file (restarts) pass their own ``db_url``.
    * A real Telegram token must never make a test send a message.
    * The developer's ``.env`` is not read either: it may hold that very token.
    """
    monkeypatch.setitem(Settings.model_config, "env_file", None)
    monkeypatch.setenv("TASKFLOW_DB_URL", "sqlite+aiosqlite:///:memory:")
    monkeypatch.delenv("TASKFLOW_TG_TOKEN", raising=False)
    monkeypatch.delenv("TASKFLOW_TG_CHAT_ID", raising=False)
