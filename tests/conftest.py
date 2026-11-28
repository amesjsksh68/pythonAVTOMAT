"""Fixtures shared by every test."""

from __future__ import annotations

import pytest


@pytest.fixture(autouse=True)
def _hermetic_settings(monkeypatch: pytest.MonkeyPatch) -> None:
    """Settings from the developer's shell must not leak into tests.

    * A service built with default settings must not create ./taskflow.db.
      ``:memory:`` is still real SQLite, just without a file; tests that care about
      the file (restarts) pass their own ``db_path``.
    * A real Telegram token must never make a test send a message.
    """
    monkeypatch.setenv("TASKFLOW_DB_PATH", ":memory:")
    monkeypatch.delenv("TASKFLOW_TG_TOKEN", raising=False)
    monkeypatch.delenv("TASKFLOW_TG_CHAT_ID", raising=False)
