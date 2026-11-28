"""SQLite storage (aiosqlite): the durable ``RunRepository`` and ``TaskRepository``.

Same interface and semantics as the in-memory repositories — the core cannot tell them
apart, and the repository contract tests run against both.

One connection per process. aiosqlite runs it on a dedicated thread and executes
statements one by one, so statements never overlap; but a *transaction* spans several
``await`` points, and another coroutine's statement issued in between would silently
join it (and be rolled back with it). Hence one ``asyncio.Lock`` around every write.
Reads take no lock: at worst they see the uncommitted writes of this same process,
which the in-memory state of the coordinator already reflects anyway.

``PRAGMA journal_mode=WAL``: readers do not block the writer and vice versa (the API
reads history while the coordinator writes), and a commit is one append to the log
instead of rewriting pages in place.
"""

from __future__ import annotations

import asyncio
import contextlib
import sqlite3
from collections.abc import AsyncIterator, Iterable, Mapping
from importlib import resources
from pathlib import Path
from typing import Any, Self

import aiosqlite

from taskflow.core.ports import StoredTask
from taskflow.models import PipelineRun, RunStatus, TaskDefinition, TaskRun

_PIPELINE_COLUMNS = "id, root_task, status, started_at, finished_at, deadline_at"
_TASK_RUN_COLUMNS = (
    "id, pipeline_run_id, task_id, status, attempt, scheduled_at, "
    "started_at, finished_at, duration_sec, error"
)


def schema_sql() -> str:
    """The DDL shipped next to this module (``schema.sql``)."""
    return resources.files("taskflow.storage").joinpath("schema.sql").read_text("utf-8")


class SqliteStorage:
    """Durable storage of tasks and runs. ``start()`` opens and migrates, ``stop()`` closes.

    Also an async context manager: ``async with SqliteStorage(path) as storage: ...``.

    ``validation_context`` is the handler registry context (see ``TaskDefinition``):
    stored definitions are validated again when loaded, so a definition whose handler
    disappeared in a new deploy fails loudly at startup instead of at its first run.
    """

    def __init__(
        self, path: str | Path, *, validation_context: Mapping[str, object] | None = None
    ) -> None:
        self._path = str(path)
        self._validation_context = validation_context
        self._conn: aiosqlite.Connection | None = None
        self._write_lock = asyncio.Lock()

    async def start(self) -> None:
        # isolation_level=None: autocommit. Python's sqlite3 otherwise opens transactions
        # implicitly before DML, and we want to see exactly where each one begins.
        conn = await aiosqlite.connect(self._path, isolation_level=None)
        conn.row_factory = aiosqlite.Row
        await conn.execute("PRAGMA journal_mode=WAL")
        # Off by default in SQLite, per connection: without it REFERENCES is decoration.
        await conn.execute("PRAGMA foreign_keys=ON")
        await conn.executescript(schema_sql())
        self._conn = conn

    async def stop(self) -> None:
        if self._conn is not None:
            await self._conn.close()
            self._conn = None

    async def __aenter__(self) -> Self:
        await self.start()
        return self

    async def __aexit__(self, *exc_info: object) -> None:
        await self.stop()

    # -- TaskRepository ---------------------------------------------------------------

    async def list_tasks(self) -> list[StoredTask]:
        rows = await self._fetch("SELECT definition, created_at FROM tasks ORDER BY id", ())
        return [
            StoredTask(
                TaskDefinition.model_validate_json(
                    row["definition"], context=self._validation_context
                ),
                row["created_at"],
            )
            for row in rows
        ]

    async def save_task(self, task: TaskDefinition, *, created_at: float) -> None:
        # Upsert that leaves created_at alone on conflict. ``enabled`` duplicates a field
        # of the JSON so it can be queried; the JSON stays the source of truth.
        async with self._transaction() as conn:
            await conn.execute(
                "INSERT INTO tasks (id, definition, enabled, created_at) VALUES (?, ?, ?, ?)"
                " ON CONFLICT (id) DO UPDATE"
                " SET definition = excluded.definition, enabled = excluded.enabled",
                (task.id, task.model_dump_json(), int(task.enabled), created_at),
            )

    async def delete_task(self, task_id: str) -> None:
        async with self._transaction() as conn:
            await conn.execute("DELETE FROM tasks WHERE id = ?", (task_id,))

    # -- RunRepository ----------------------------------------------------------------

    async def create_pipeline_run(
        self, *, root_task: str, started_at: float, deadline_at: float | None
    ) -> tuple[PipelineRun, TaskRun]:
        # One transaction: a pipeline run without its root task run would never start
        # and never finish (PLAN.md 5.10).
        async with self._transaction() as conn:
            cursor = await conn.execute(
                "INSERT INTO pipeline_runs (root_task, status, started_at, deadline_at)"
                " VALUES (?, ?, ?, ?)",
                (root_task, RunStatus.RUNNING, started_at, deadline_at),
            )
            pipeline_id = _last_id(cursor)
            root = await self._insert_task_run(
                conn, pipeline_id, root_task, RunStatus.PENDING, started_at
            )
        pipeline = PipelineRun(
            id=pipeline_id,
            root_task=root_task,
            status=RunStatus.RUNNING,
            started_at=started_at,
            deadline_at=deadline_at,
        )
        return pipeline, root

    async def create_task_run(
        self, *, pipeline_run_id: int, task_id: str, status: RunStatus, scheduled_at: float
    ) -> TaskRun:
        async with self._transaction() as conn:
            try:
                return await self._insert_task_run(
                    conn, pipeline_run_id, task_id, status, scheduled_at
                )
            except sqlite3.IntegrityError as exc:
                # The foreign key: same KeyError as the in-memory repository.
                raise KeyError(f"pipeline run {pipeline_run_id} does not exist") from exc

    async def save_task_run(self, run: TaskRun) -> None:
        await self._update(
            "UPDATE task_runs SET pipeline_run_id = ?, task_id = ?, status = ?, attempt = ?,"
            " scheduled_at = ?, started_at = ?, finished_at = ?, duration_sec = ?, error = ?"
            " WHERE id = ?",
            (
                run.pipeline_run_id,
                run.task_id,
                run.status,
                run.attempt,
                run.scheduled_at,
                run.started_at,
                run.finished_at,
                run.duration_sec,
                run.error,
                run.id,
            ),
            what=f"task run {run.id}",
        )

    async def save_pipeline_run(self, run: PipelineRun) -> None:
        await self._update(
            "UPDATE pipeline_runs SET root_task = ?, status = ?, started_at = ?,"
            " finished_at = ?, deadline_at = ? WHERE id = ?",
            (run.root_task, run.status, run.started_at, run.finished_at, run.deadline_at, run.id),
            what=f"pipeline run {run.id}",
        )

    async def get_pipeline_run(self, pipeline_run_id: int) -> PipelineRun | None:
        rows = await self._fetch(
            f"SELECT {_PIPELINE_COLUMNS} FROM pipeline_runs WHERE id = ?", (pipeline_run_id,)
        )
        return PipelineRun.model_validate(dict(rows[0])) if rows else None

    async def unfinished_pipeline_runs(self) -> list[PipelineRun]:
        rows = await self._fetch(
            f"SELECT {_PIPELINE_COLUMNS} FROM pipeline_runs WHERE status = ? ORDER BY id",
            (RunStatus.RUNNING,),
        )
        return [PipelineRun.model_validate(dict(row)) for row in rows]

    async def last_pipeline_started_at(self, root_task: str) -> float | None:
        rows = await self._fetch(
            "SELECT MAX(started_at) FROM pipeline_runs WHERE root_task = ?", (root_task,)
        )
        last: float | None = rows[0][0]
        return last

    async def pipeline_task_runs(self, pipeline_run_id: int) -> list[TaskRun]:
        rows = await self._fetch(
            f"SELECT {_TASK_RUN_COLUMNS} FROM task_runs WHERE pipeline_run_id = ? ORDER BY id",
            (pipeline_run_id,),
        )
        return _task_runs(rows)

    async def list_task_runs(
        self, *, task_id: str | None = None, status: RunStatus | None = None, limit: int = 50
    ) -> list[TaskRun]:
        # "? IS NULL OR column = ?" keeps one static statement for every filter
        # combination instead of gluing SQL strings together.
        rows = await self._fetch(
            f"SELECT {_TASK_RUN_COLUMNS} FROM task_runs"
            " WHERE (? IS NULL OR task_id = ?) AND (? IS NULL OR status = ?)"
            " ORDER BY id DESC LIMIT ?",
            (task_id, task_id, status, status, limit),
        )
        return _task_runs(rows)

    async def task_duration_history(self, limit: int = 50) -> dict[str, list[float]]:
        rows = await self._fetch(
            "SELECT task_id, duration_sec FROM task_runs"
            " WHERE status = ? AND duration_sec IS NOT NULL"
            " ORDER BY task_id, finished_at ASC",
            (RunStatus.SUCCESS,),
        )
        buckets: dict[str, list[float]] = {}
        for row in rows:
            buckets.setdefault(row["task_id"], []).append(row["duration_sec"])
        return {tid: durations[-limit:] for tid, durations in buckets.items()}

    async def run_duration_history(self, limit: int = 50) -> list[dict[str, float]]:
        """Last ``limit`` fully-successful pipeline runs as [{task_id: duration}].

        A run counts as "fully successful" when its pipeline_run status is SUCCESS.
        Ordered oldest-first so the warm-up adds in the same order as they happened.
        """
        # Fetch the last `limit` pipeline runs that completed with SUCCESS.
        run_rows = await self._fetch(
            "SELECT id FROM pipeline_runs WHERE status = ? ORDER BY id DESC LIMIT ?",
            (RunStatus.SUCCESS, limit),
        )
        if not run_rows:
            return []
        run_ids = [row["id"] for row in run_rows]
        placeholders = ",".join("?" * len(run_ids))
        task_rows = await self._fetch(
            f"SELECT pipeline_run_id, task_id, duration_sec FROM task_runs"
            f" WHERE pipeline_run_id IN ({placeholders})"
            f" AND status = ? AND duration_sec IS NOT NULL",
            (*run_ids, RunStatus.SUCCESS),
        )
        buckets: dict[int, dict[str, float]] = {}
        for row in task_rows:
            rid = row["pipeline_run_id"]
            buckets.setdefault(rid, {})[row["task_id"]] = row["duration_sec"]
        # Return in ascending (oldest-first) order.
        return [buckets[rid] for rid in reversed(run_ids) if rid in buckets]

    async def save_forecast_snapshot(
        self,
        *,
        pipeline_run_id: int,
        taken_at: float,
        progress: float,
        method: str,
        strategy: str,
        predicted_finish_at: float,
    ) -> None:
        async with self._transaction() as conn:
            await conn.execute(
                "INSERT INTO forecast_snapshots"
                " (pipeline_run_id, taken_at, progress, method, strategy, predicted_finish_at)"
                " VALUES (?, ?, ?, ?, ?, ?)",
                (pipeline_run_id, taken_at, progress, method, strategy, predicted_finish_at),
            )

    # -- helpers ----------------------------------------------------------------------

    @property
    def _connection(self) -> aiosqlite.Connection:
        if self._conn is None:
            raise RuntimeError("SqliteStorage is not started")
        return self._conn

    @contextlib.asynccontextmanager
    async def _transaction(self) -> AsyncIterator[aiosqlite.Connection]:
        conn = self._connection
        async with self._write_lock:
            # IMMEDIATE takes the write lock now rather than at the first write, so a
            # second process (stage 6 workers) cannot sneak in between our statements.
            await conn.execute("BEGIN IMMEDIATE")
            try:
                yield conn
            except BaseException:
                await conn.execute("ROLLBACK")
                raise
            await conn.execute("COMMIT")

    async def _update(self, sql: str, params: Iterable[Any], *, what: str) -> None:
        async with self._transaction() as conn:
            cursor = await conn.execute(sql, tuple(params))
            if cursor.rowcount == 0:
                raise KeyError(f"{what} does not exist")

    async def _fetch(self, sql: str, params: Iterable[Any]) -> list[sqlite3.Row]:
        async with self._connection.execute(sql, tuple(params)) as cursor:
            return list(await cursor.fetchall())

    @staticmethod
    async def _insert_task_run(
        conn: aiosqlite.Connection,
        pipeline_run_id: int,
        task_id: str,
        status: RunStatus,
        scheduled_at: float,
    ) -> TaskRun:
        cursor = await conn.execute(
            "INSERT INTO task_runs (pipeline_run_id, task_id, status, attempt, scheduled_at)"
            " VALUES (?, ?, ?, 0, ?)",
            (pipeline_run_id, task_id, status, scheduled_at),
        )
        return TaskRun(
            id=_last_id(cursor),
            pipeline_run_id=pipeline_run_id,
            task_id=task_id,
            status=status,
            scheduled_at=scheduled_at,
        )


def _last_id(cursor: aiosqlite.Cursor) -> int:
    row_id = cursor.lastrowid
    if row_id is None:  # pragma: no cover - INSERT always sets it
        raise RuntimeError("INSERT did not produce a row id")
    return row_id


def _task_runs(rows: Iterable[sqlite3.Row]) -> list[TaskRun]:
    return [TaskRun.model_validate(dict(row)) for row in rows]
