"""Shared fixtures for API tests: a service on the in-memory repository."""

from __future__ import annotations

from collections.abc import Iterator
from typing import Any

import pytest
from fastapi.testclient import TestClient

from taskflow.api.app import create_app
from taskflow.config import Settings
from taskflow.main import build_core


@pytest.fixture
def client() -> Iterator[TestClient]:
    app = create_app(build_core(Settings(max_concurrent=4, max_active_runs=1, retry_seed=1)))
    with TestClient(app) as test_client:  # `with` runs the lifespan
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
