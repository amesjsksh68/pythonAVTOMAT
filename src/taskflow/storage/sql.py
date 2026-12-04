"""SQL storage on SQLAlchemy: the durable ``RunRepository`` and ``TaskRepository``.

Same interface and semantics as the in-memory repositories — the core cannot tell them
apart, and the repository contract tests run against both.

The database is chosen by a SQLAlchemy URL with an async driver, nothing else changes::

    sqlite+aiosqlite:///taskflow.db                         (default)
    sqlite+aiosqlite:///:memory:                            (throwaway)
    postgresql+asyncpg://user:password@host:5432/taskflow   (``uv sync --extra postgres``)

Every statement is built with SQLAlchemy Core, never as SQL text, so the dialect renders
it for whichever database the URL names. The only per-database code is the SQLite setup
in ``_configure_sqlite``.

Writes go through one ``asyncio.Lock``: a transaction spans several ``await`` points, and
this keeps the in-process order of writes the order in which the coordinator issued them
(and on SQLite, where only one writer exists at a time, avoids waiting on the file lock).
Reads take no lock, except on a database that lives in a single shared connection
(SQLite ``:memory:``), where a read in the middle of a write would end up inside its
transaction.
"""

from __future__ import annotations

import asyncio
import contextlib
from collections.abc import AsyncIterator, Mapping, Sequence
from pathlib import Path
from typing import Any, Self

from sqlalchemy import Executable, Row, and_, event, func, insert, select, update
from sqlalchemy.exc import IntegrityError
from sqlalchemy.ext.asyncio import AsyncConnection, AsyncEngine, create_async_engine
from sqlalchemy.pool import StaticPool

from taskflow.core.ports import StoredTask
from taskflow.models import PipelineRun, RunStatus, TaskDefinition, TaskRun
from taskflow.storage.tables import forecast_snapshots, metadata, pipeline_runs, task_runs, tasks

_PIPELINE_COLUMNS = (
    pipeline_runs.c.id,
    pipeline_runs.c.root_task,
    pipeline_runs.c.status,
    pipeline_runs.c.started_at,
    pipeline_runs.c.finished_at,
    pipeline_runs.c.deadline_at,
)
_TASK_RUN_COLUMNS = (
    task_runs.c.id,
    task_runs.c.pipeline_run_id,
    task_runs.c.task_id,
    task_runs.c.status,
    task_runs.c.attempt,
    task_runs.c.scheduled_at,
    task_runs.c.started_at,
    task_runs.c.finished_at,
    task_runs.c.duration_sec,
    task_runs.c.error,
)


def sqlite_url(path: str | Path) -> str:
    """URL of a SQLite file (or ``':memory:'``) for the async ``aiosqlite`` driver."""
    target = path if str(path) == ":memory:" else Path(path).as_posix()
    return f"sqlite+aiosqlite:///{target}"


class SqlStorage:
    """Durable storage of tasks and runs. ``start()`` connects and creates missing tables,
    ``stop()`` disposes of the connection pool.

    Also an async context manager: ``async with SqlStorage(url) as storage: ...``.

    ``validation_context`` is the handler registry context (see ``TaskDefinition``):
    stored definitions are validated again when loaded, so a definition whose handler
    disappeared in a new deploy fails loudly at startup instead of at its first run.
    ``engine_options`` go to ``create_async_engine`` as they are (pool size, echo, ...).
    """

    def __init__(
        self,
        url: str,
        *,
        validation_context: Mapping[str, object] | None = None,
        engine_options: Mapping[str, Any] | None = None,
    ) -> None:
        self._url = url
        self._validation_context = validation_context
        self._engine_options = dict(engine_options or {})
        self._engine: AsyncEngine | None = None
        self._write_lock = asyncio.Lock()
        self._read_lock: asyncio.Lock | None = None

    async def start(self) -> None:
        engine = create_async_engine(self._url, **self._engine_options)
        if engine.dialect.name == "sqlite":
            _configure_sqlite(engine)
        try:
            async with engine.begin() as conn:
                await conn.run_sync(metadata.create_all)
        except BaseException:
            await engine.dispose()
            raise
        # One connection for everyone: reads must not interleave with a transaction.
        self._read_lock = self._write_lock if isinstance(engine.pool, StaticPool) else None
        self._engine = engine

    async def stop(self) -> None:
        if self._engine is not None:
            await self._engine.dispose()
            self._engine = None

    async def __aenter__(self) -> Self:
        await self.start()
        return self

    async def __aexit__(self, *exc_info: object) -> None:
        await self.stop()

    # -- TaskRepository ---------------------------------------------------------------

    async def list_tasks(self) -> list[StoredTask]:
        rows = await self._fetch(
            select(tasks.c.definition, tasks.c.created_at).order_by(tasks.c.id)
        )
        return [
            StoredTask(
                TaskDefinition.model_validate_json(
                    row.definition, context=self._validation_context
                ),
                row.created_at,
            )
            for row in rows
        ]

    async def save_task(self, task: TaskDefinition, *, created_at: float) -> None:
        # Upsert that leaves created_at alone when the task exists. Written as UPDATE,
        # then INSERT if nothing was updated, because ON CONFLICT is not portable across
        # databases. ``enabled`` duplicates a field of the JSON so it can be queried; the
        # JSON stays the source of truth.
        values = {"definition": task.model_dump_json(), "enabled": task.enabled}
        async with self._transaction() as conn:
            result = await conn.execute(update(tasks).where(tasks.c.id == task.id), values)
            if result.rowcount == 0:
                await conn.execute(
                    insert(tasks), {"id": task.id, "created_at": created_at, **values}
                )

    async def delete_task(self, task_id: str) -> None:
        async with self._transaction() as conn:
            await conn.execute(tasks.delete().where(tasks.c.id == task_id))

    # -- RunRepository ----------------------------------------------------------------

    async def create_pipeline_run(
        self, *, root_task: str, started_at: float, deadline_at: float | None
    ) -> tuple[PipelineRun, TaskRun]:
        # One transaction: a pipeline run without its root task run would never start
        # and never finish (PLAN.md 5.10).
        async with self._transaction() as conn:
            result = await conn.execute(
                insert(pipeline_runs),
                {
                    "root_task": root_task,
                    "status": RunStatus.RUNNING,
                    "started_at": started_at,
                    "deadline_at": deadline_at,
                },
            )
            pipeline_id = _inserted_id(result.inserted_primary_key)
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
            except IntegrityError as exc:
                # The foreign key: same KeyError as the in-memory repository.
                raise KeyError(f"pipeline run {pipeline_run_id} does not exist") from exc

    async def save_task_run(self, run: TaskRun) -> None:
        await self._update(
            update(task_runs)
            .where(task_runs.c.id == run.id)
            .values(run.model_dump(exclude={"id"})),
            what=f"task run {run.id}",
        )

    async def save_pipeline_run(self, run: PipelineRun) -> None:
        await self._update(
            update(pipeline_runs)
            .where(pipeline_runs.c.id == run.id)
            .values(run.model_dump(exclude={"id"})),
            what=f"pipeline run {run.id}",
        )

    async def get_pipeline_run(self, pipeline_run_id: int) -> PipelineRun | None:
        rows = await self._fetch(
            select(*_PIPELINE_COLUMNS).where(pipeline_runs.c.id == pipeline_run_id)
        )
        return PipelineRun.model_validate(rows[0]._asdict()) if rows else None

    async def unfinished_pipeline_runs(self) -> list[PipelineRun]:
        rows = await self._fetch(
            select(*_PIPELINE_COLUMNS)
            .where(pipeline_runs.c.status == RunStatus.RUNNING)
            .order_by(pipeline_runs.c.id)
        )
        return [PipelineRun.model_validate(row._asdict()) for row in rows]

    async def last_pipeline_started_at(self, root_task: str) -> float | None:
        rows = await self._fetch(
            select(func.max(pipeline_runs.c.started_at)).where(
                pipeline_runs.c.root_task == root_task
            )
        )
        last: float | None = rows[0][0]
        return last

    async def pipeline_task_runs(self, pipeline_run_id: int) -> list[TaskRun]:
        rows = await self._fetch(
            select(*_TASK_RUN_COLUMNS)
            .where(task_runs.c.pipeline_run_id == pipeline_run_id)
            .order_by(task_runs.c.id)
        )
        return _task_runs(rows)

    async def list_task_runs(
        self, *, task_id: str | None = None, status: RunStatus | None = None, limit: int = 50
    ) -> list[TaskRun]:
        query = select(*_TASK_RUN_COLUMNS).order_by(task_runs.c.id.desc()).limit(limit)
        if task_id is not None:
            query = query.where(task_runs.c.task_id == task_id)
        if status is not None:
            query = query.where(task_runs.c.status == status)
        return _task_runs(await self._fetch(query))

    async def task_duration_history(self, limit: int = 50) -> dict[str, list[float]]:
        rows = await self._fetch(
            select(task_runs.c.task_id, task_runs.c.duration_sec)
            .where(
                and_(
                    task_runs.c.status == RunStatus.SUCCESS,
                    task_runs.c.duration_sec.is_not(None),
                )
            )
            .order_by(task_runs.c.task_id, task_runs.c.finished_at.asc())
        )
        buckets: dict[str, list[float]] = {}
        for row in rows:
            buckets.setdefault(row.task_id, []).append(row.duration_sec)
        return {tid: durations[-limit:] for tid, durations in buckets.items()}

    async def run_duration_history(self, limit: int = 50) -> list[dict[str, float]]:
        """Last ``limit`` fully-successful pipeline runs as [{task_id: duration}].

        A run counts as "fully successful" when its pipeline_run status is SUCCESS.
        Ordered oldest-first so the warm-up adds in the same order as they happened.
        """
        run_rows = await self._fetch(
            select(pipeline_runs.c.id)
            .where(pipeline_runs.c.status == RunStatus.SUCCESS)
            .order_by(pipeline_runs.c.id.desc())
            .limit(limit)
        )
        if not run_rows:
            return []
        run_ids = [row.id for row in run_rows]
        task_rows = await self._fetch(
            select(task_runs.c.pipeline_run_id, task_runs.c.task_id, task_runs.c.duration_sec)
            .where(task_runs.c.pipeline_run_id.in_(run_ids))
            .where(task_runs.c.status == RunStatus.SUCCESS)
            .where(task_runs.c.duration_sec.is_not(None))
        )
        buckets: dict[int, dict[str, float]] = {}
        for row in task_rows:
            buckets.setdefault(row.pipeline_run_id, {})[row.task_id] = row.duration_sec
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
                insert(forecast_snapshots),
                {
                    "pipeline_run_id": pipeline_run_id,
                    "taken_at": taken_at,
                    "progress": progress,
                    "method": method,
                    "strategy": strategy,
                    "predicted_finish_at": predicted_finish_at,
                },
            )

    # -- helpers ----------------------------------------------------------------------

    @property
    def _db(self) -> AsyncEngine:
        if self._engine is None:
            raise RuntimeError("SqlStorage is not started")
        return self._engine

    @contextlib.asynccontextmanager
    async def _transaction(self) -> AsyncIterator[AsyncConnection]:
        engine = self._db
        async with self._write_lock, engine.begin() as conn:
            # engine.begin(): COMMIT on success, ROLLBACK on any exception.
            yield conn

    async def _update(self, statement: Executable, *, what: str) -> None:
        async with self._transaction() as conn:
            result = await conn.execute(statement)
            if result.rowcount == 0:
                raise KeyError(f"{what} does not exist")

    async def _fetch(self, query: Executable) -> Sequence[Row[Any]]:
        engine = self._db
        lock = self._read_lock or contextlib.nullcontext()
        async with lock, engine.connect() as conn:
            result = await conn.execute(query)
            return result.all()

    @staticmethod
    async def _insert_task_run(
        conn: AsyncConnection,
        pipeline_run_id: int,
        task_id: str,
        status: RunStatus,
        scheduled_at: float,
    ) -> TaskRun:
        result = await conn.execute(
            insert(task_runs),
            {
                "pipeline_run_id": pipeline_run_id,
                "task_id": task_id,
                "status": status,
                "attempt": 0,
                "scheduled_at": scheduled_at,
            },
        )
        return TaskRun(
            id=_inserted_id(result.inserted_primary_key),
            pipeline_run_id=pipeline_run_id,
            task_id=task_id,
            status=status,
            scheduled_at=scheduled_at,
        )


def _configure_sqlite(engine: AsyncEngine) -> None:
    """Per-connection SQLite settings, applied whenever the pool opens a connection.

    ``journal_mode=WAL``: readers do not block the writer and vice versa (the API reads
    history while the coordinator writes), and a commit is one append to the log instead
    of rewriting pages in place. ``foreign_keys=ON``: off by default in SQLite, per
    connection; without it REFERENCES is decoration.
    """

    @event.listens_for(engine.sync_engine, "connect")
    def _on_connect(dbapi_connection: Any, _record: object) -> None:
        cursor = dbapi_connection.cursor()
        try:
            cursor.execute("PRAGMA journal_mode=WAL")
            cursor.execute("PRAGMA foreign_keys=ON")
        finally:
            cursor.close()


def _inserted_id(primary_key: Sequence[Any] | None) -> int:
    if not primary_key or primary_key[0] is None:  # pragma: no cover - INSERT always sets it
        raise RuntimeError("INSERT did not produce a row id")
    return int(primary_key[0])


def _task_runs(rows: Sequence[Row[Any]]) -> list[TaskRun]:
    return [TaskRun.model_validate(row._asdict()) for row in rows]
