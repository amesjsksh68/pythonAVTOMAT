"""Task repository contract, checked against the in-memory one and SQL storage."""

from __future__ import annotations

from collections.abc import AsyncIterator
from pathlib import Path

import pytest
from pydantic import ValidationError

from taskflow.core.ports import StoredTask, TaskRepository
from taskflow.handlers.registry import validation_context
from taskflow.storage.memory import InMemoryTaskRepository
from taskflow.storage.sql import SqlStorage, sqlite_url
from tests.factories import define
from tests.sql_backends import SQL_BACKENDS, open_sql


@pytest.fixture(params=["memory", *SQL_BACKENDS])
async def tasks(request: pytest.FixtureRequest, tmp_path: Path) -> AsyncIterator[TaskRepository]:
    if request.param == "memory":
        yield InMemoryTaskRepository()
        return
    async with open_sql(request.param, tmp_path, validation_context=validation_context()) as db:
        yield db


async def test_saved_definitions_come_back_sorted_and_equal(tasks: TaskRepository) -> None:
    fetch = define(
        "fetch",
        schedule={"kind": "cron", "value": "0 9 * * *", "timezone": "Asia/Yekaterinburg"},
        params={"seconds": 2, "jitter": 0.3},
        retry={"max_attempts": 5, "base_delay": 1, "max_delay": 10},
        deadline="09:30",
        catchup=True,
    )
    stats = define("stats", ["fetch"])

    await tasks.save_task(stats, created_at=20.0)
    await tasks.save_task(fetch, created_at=10.0)

    assert await tasks.list_tasks() == [StoredTask(fetch, 10.0), StoredTask(stats, 20.0)]


async def test_replacing_keeps_the_first_created_at(tasks: TaskRepository) -> None:
    await tasks.save_task(define("fetch", root=True), created_at=10.0)
    disabled = define("fetch", root=True, enabled=False)

    await tasks.save_task(disabled, created_at=99.0)

    assert await tasks.list_tasks() == [StoredTask(disabled, 10.0)]


async def test_delete_removes_and_tolerates_missing_ids(tasks: TaskRepository) -> None:
    await tasks.save_task(define("fetch", root=True), created_at=1.0)

    await tasks.delete_task("fetch")
    await tasks.delete_task("never_there")

    assert await tasks.list_tasks() == []


async def test_stored_definition_is_validated_again_on_load(tmp_path: Path) -> None:
    # A deploy removed the handler: loading must fail loudly, not run it hours later.
    url = sqlite_url(tmp_path / "t.db")
    async with SqlStorage(url) as db:
        await db.save_task(define("fetch", root=True), created_at=1.0)

    async with SqlStorage(url, validation_context={"handlers": {}}) as db:
        with pytest.raises(ValidationError, match="unknown handler"):
            await db.list_tasks()
