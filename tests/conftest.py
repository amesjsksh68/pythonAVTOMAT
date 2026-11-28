"""Fixtures shared by every test."""

from __future__ import annotations

import pytest


@pytest.fixture(autouse=True)
def _throwaway_database(monkeypatch: pytest.MonkeyPatch) -> None:
    """A service built with default settings must not create ./taskflow.db.

    ``:memory:`` is still real SQLite, just without a file. Tests that care about the
    file (restarts) pass their own ``db_path``.
    """
    monkeypatch.setenv("TASKFLOW_DB_PATH", ":memory:")
