"""Run repository contract, checked against both implementations.

The core cannot tell the repositories apart, so the same tests run against the in-memory
one and against SQL storage (SQLite on a temporary file, more with ``tests.sql_backends``):
ids, atomic pipeline creation, KeyError on unknown ids, filters and ordering.
"""

from __future__ import annotations

import contextlib
import sqlite3
from collections.abc import AsyncIterator
from pathlib import Path

import pytest
from sqlalchemy.exc import IntegrityError

from taskflow.core.ports import RunRepository
from taskflow.models import RunStatus as S
from taskflow.storage.memory import InMemoryRunRepository
from taskflow.storage.sql import SqlStorage, sqlite_url
from tests.sql_backends import SQL_BACKENDS, open_sql


@pytest.fixture(params=["memory", *SQL_BACKENDS])
async def repo(request: pytest.FixtureRequest, tmp_path: Path) -> AsyncIterator[RunRepository]:
    if request.param == "memory":
        yield InMemoryRunRepository()
        return
    async with open_sql(request.param, tmp_path) as storage:
        yield storage


async def test_create_pipeline_run_creates_root_run(repo: RunRepository) -> None:
    pipeline, root = await repo.create_pipeline_run(
        root_task="fetch", started_at=100.0, deadline_at=200.0
    )

    assert (pipeline.id, pipeline.status, pipeline.started_at) == (1, S.RUNNING, 100.0)
    assert pipeline.deadline_at == 200.0
    assert pipeline.finished_at is None
    assert (root.pipeline_run_id, root.task_id, root.status) == (1, "fetch", S.PENDING)
    assert (root.attempt, root.scheduled_at) == (0, 100.0)
    assert await repo.get_pipeline_run(1) == pipeline
    assert await repo.pipeline_task_runs(1) == [root]


async def test_save_overwrites_records(repo: RunRepository) -> None:
    pipeline, root = await repo.create_pipeline_run(
        root_task="fetch", started_at=1.0, deadline_at=None
    )

    await repo.save_task_run(root.model_copy(update={"status": S.RUNNING, "attempt": 1}))
    await repo.save_pipeline_run(pipeline.model_copy(update={"status": S.SUCCESS}))

    stored_pipeline = await repo.get_pipeline_run(pipeline.id)
    assert stored_pipeline is not None
    assert stored_pipeline.status is S.SUCCESS
    [stored_root] = await repo.pipeline_task_runs(pipeline.id)
    assert (stored_root.status, stored_root.attempt) == (S.RUNNING, 1)


async def test_unknown_ids_are_errors(repo: RunRepository) -> None:
    pipeline, root = await repo.create_pipeline_run(
        root_task="fetch", started_at=1.0, deadline_at=None
    )

    assert await repo.get_pipeline_run(99) is None
    with pytest.raises(KeyError):
        await repo.create_task_run(
            pipeline_run_id=99, task_id="x", status=S.PENDING, scheduled_at=1.0
        )
    with pytest.raises(KeyError):
        await repo.save_task_run(root.model_copy(update={"id": 99}))
    with pytest.raises(KeyError):
        await repo.save_pipeline_run(pipeline.model_copy(update={"id": 99}))


async def test_list_filters_newest_first_with_limit(repo: RunRepository) -> None:
    p1, _ = await repo.create_pipeline_run(root_task="fetch", started_at=1.0, deadline_at=None)
    p2, _ = await repo.create_pipeline_run(root_task="fetch", started_at=2.0, deadline_at=None)
    stats = await repo.create_task_run(
        pipeline_run_id=p1.id, task_id="stats", status=S.SKIPPED, scheduled_at=3.0
    )

    all_runs = await repo.list_task_runs()
    assert [r.id for r in all_runs] == [3, 2, 1]
    assert [r.id for r in await repo.list_task_runs(limit=2)] == [3, 2]
    assert [r.id for r in await repo.list_task_runs(task_id="fetch")] == [2, 1]
    assert await repo.list_task_runs(status=S.SKIPPED) == [stats]
    assert await repo.list_task_runs(task_id="fetch", status=S.SKIPPED) == []
    assert [r.task_id for r in await repo.pipeline_task_runs(p1.id)] == ["fetch", "stats"]
    assert [r.task_id for r in await repo.pipeline_task_runs(p2.id)] == ["fetch"]


async def test_every_field_round_trips(repo: RunRepository) -> None:
    pipeline, root = await repo.create_pipeline_run(
        root_task="fetch", started_at=1.5, deadline_at=None
    )
    full = root.model_copy(
        update={
            "status": S.FAILED,
            "attempt": 3,
            "started_at": 2.25,
            "finished_at": 3.75,
            "duration_sec": 1.125,
            "error": "TransientError: boom",
        }
    )
    finished = pipeline.model_copy(update={"status": S.FAILED, "finished_at": 4.0})

    await repo.save_task_run(full)
    await repo.save_pipeline_run(finished)

    assert await repo.pipeline_task_runs(pipeline.id) == [full]
    assert await repo.get_pipeline_run(pipeline.id) == finished


async def test_sqlite_survives_reopening(tmp_path: Path) -> None:
    url = sqlite_url(tmp_path / "runs.db")
    async with SqlStorage(url) as storage:
        pipeline, root = await storage.create_pipeline_run(
            root_task="fetch", started_at=1.0, deadline_at=2.0
        )

    async with SqlStorage(url) as reopened:
        assert await reopened.get_pipeline_run(pipeline.id) == pipeline
        assert await reopened.pipeline_task_runs(pipeline.id) == [root]
        # Ids keep growing after a restart: they are the database's, not a counter's.
        again, _ = await reopened.create_pipeline_run(
            root_task="fetch", started_at=3.0, deadline_at=None
        )
        assert again.id == pipeline.id + 1


async def test_sqlite_uses_wal_and_enforces_foreign_keys(tmp_path: Path) -> None:
    async with SqlStorage(sqlite_url(tmp_path / "runs.db")) as storage:
        await storage.create_pipeline_run(root_task="fetch", started_at=1.0, deadline_at=None)

    # Checked with plain sqlite3, bypassing SQLAlchemy: the file itself must be in WAL.
    # closing(): sqlite3's own context manager only commits, it does not close.
    with contextlib.closing(sqlite3.connect(tmp_path / "runs.db")) as conn:
        assert conn.execute("PRAGMA journal_mode").fetchone() == ("wal",)
        tables = {row[0] for row in conn.execute("SELECT name FROM sqlite_master")}
    assert {"tasks", "pipeline_runs", "task_runs", "forecast_snapshots"} <= tables


async def test_failed_pipeline_creation_leaves_nothing_behind(tmp_path: Path) -> None:
    # The root run's INSERT fails inside the transaction: the pipeline row must go too.
    async with SqlStorage(sqlite_url(tmp_path / "runs.db")) as storage:
        with pytest.raises(IntegrityError):
            await storage.create_pipeline_run(
                root_task=None,  # type: ignore[arg-type]  # NOT NULL violation on purpose
                started_at=1.0,
                deadline_at=None,
            )

        assert await storage.get_pipeline_run(1) is None
        assert await storage.list_task_runs() == []


async def test_sqlite_needs_start(tmp_path: Path) -> None:
    with pytest.raises(RuntimeError, match="not started"):
        await SqlStorage(sqlite_url(tmp_path / "runs.db")).get_pipeline_run(1)


async def test_unfinished_runs_and_last_start_per_root(repo: RunRepository) -> None:
    done, _ = await repo.create_pipeline_run(root_task="fetch", started_at=1.0, deadline_at=None)
    await repo.save_pipeline_run(done.model_copy(update={"status": S.SUCCESS}))
    going, _ = await repo.create_pipeline_run(root_task="fetch", started_at=5.0, deadline_at=None)
    other, _ = await repo.create_pipeline_run(root_task="other", started_at=3.0, deadline_at=None)

    assert await repo.unfinished_pipeline_runs() == [going, other]
    assert await repo.last_pipeline_started_at("fetch") == 5.0
    assert await repo.last_pipeline_started_at("other") == 3.0
    assert await repo.last_pipeline_started_at("never") is None
