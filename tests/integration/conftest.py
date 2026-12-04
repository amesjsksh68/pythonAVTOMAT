"""Shared fixtures for API tests: the real service on a SQLite file."""

from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest
from fastapi.testclient import TestClient

from taskflow.api.app import create_app
from taskflow.config import Settings
from taskflow.main import build_core
from taskflow.storage.sql import sqlite_url


@pytest.fixture
def db_path(tmp_path: Path) -> Path:
    return tmp_path / "taskflow.db"


def service(db_path: Path) -> TestClient:
    """A fresh service process on ``db_path``; enter it with ``with`` to run the lifespan."""
    settings = Settings(
        max_concurrent=4, max_active_runs=1, retry_seed=1, db_url=sqlite_url(db_path)
    )
    return TestClient(create_app(build_core(settings)))


@pytest.fixture
def client(db_path: Path) -> Iterator[TestClient]:
    with service(db_path) as test_client:  # `with` runs the lifespan
        yield test_client


def task_body(
    task_id: str, depends_on: list[str] | None = None, *, seconds: float = 0, **extra: Any
) -> dict[str, Any]:
    """A valid POST /tasks body; tasks without dependencies get an hourly schedule."""
    body: dict[str, Any] = {
        "id": task_id,
        "handler": "sleep",
        "params": {"seconds": seconds},
        "depends_on": depends_on or [],
    }
    if not depends_on:
        body["schedule"] = {"kind": "interval", "value": "3600"}
    return {**body, **extra}
