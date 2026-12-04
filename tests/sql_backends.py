"""Databases the SQL storage contract tests run against.

Always SQLite on a temporary file. With ``TASKFLOW_TEST_DB_URL`` set, also that database,
for example a local PostgreSQL::

    TASKFLOW_TEST_DB_URL=postgresql+asyncpg://postgres:postgres@localhost/taskflow_test

Its tables are dropped before every test (ids must start at 1), so never point it at a
database with data you want to keep.
"""

from __future__ import annotations

import contextlib
import os
from collections.abc import AsyncIterator, Mapping
from pathlib import Path

from sqlalchemy.ext.asyncio import create_async_engine

from taskflow.storage.sql import SqlStorage, sqlite_url
from taskflow.storage.tables import metadata

EXTERNAL_DB_ENV = "TASKFLOW_TEST_DB_URL"
SQL_BACKENDS = ["sqlite", *(["external"] if os.environ.get(EXTERNAL_DB_ENV) else [])]


@contextlib.asynccontextmanager
async def open_sql(
    backend: str, tmp_path: Path, *, validation_context: Mapping[str, object] | None = None
) -> AsyncIterator[SqlStorage]:
    """A started, empty ``SqlStorage`` on ``backend`` (one of ``SQL_BACKENDS``)."""
    if backend == "sqlite":
        url = sqlite_url(tmp_path / "taskflow.db")
    else:
        url = os.environ[EXTERNAL_DB_ENV]
        await _drop_tables(url)
    async with SqlStorage(url, validation_context=validation_context) as storage:
        yield storage


async def _drop_tables(url: str) -> None:
    engine = create_async_engine(url)
    try:
        async with engine.begin() as conn:
            await conn.run_sync(metadata.drop_all)
    finally:
        await engine.dispose()
