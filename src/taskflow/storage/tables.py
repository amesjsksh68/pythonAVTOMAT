"""Taskflow schema (PLAN.md 5.10) as SQLAlchemy Core tables, independent of the database.

``metadata.create_all`` runs on every start and only creates what is missing, so it is
idempotent like the ``CREATE ... IF NOT EXISTS`` script it replaces. It does not alter
existing tables: a schema change needs a migration tool (Alembic) on top of ``metadata``.

Every *_at column is wall-clock UTC Unix seconds (Clock.wall()). Monotonic values are
never stored: they mean nothing after a restart. duration_sec is the exception that
proves the rule — a *difference* of two monotonic readings, which stays meaningful.

Deviation from the plan, agreed: pipeline_runs.root_task and task_runs.task_id do NOT
reference tasks(id). Run history outlives a deleted definition, and with foreign keys
enforced such a reference would make DELETE /tasks/{id} fail for any task that ever
ran. The reference that matters for integrity, task_runs -> pipeline_runs, stays.

String lengths: task ids are at most 64 characters (``TaskDefinition.id``) and statuses
are short words. SQLite and PostgreSQL ignore or barely use the length, but MySQL needs
one for an indexed VARCHAR, so the columns carry it.
"""

from __future__ import annotations

from sqlalchemy import (
    Boolean,
    Column,
    Float,
    ForeignKey,
    Index,
    Integer,
    MetaData,
    String,
    Table,
    Text,
)

_ID = 64
_STATUS = 16
_WORD = 32

metadata = MetaData()

tasks = Table(
    "tasks",
    metadata,
    Column("id", String(_ID), primary_key=True),
    Column("definition", Text, nullable=False),  # TaskDefinition as JSON
    Column("enabled", Boolean, nullable=False, default=True),
    Column("created_at", Float, nullable=False),
)

pipeline_runs = Table(
    "pipeline_runs",
    metadata,
    Column("id", Integer, primary_key=True, autoincrement=True),
    Column("root_task", String(_ID), nullable=False),
    Column("status", String(_STATUS), nullable=False),
    Column("started_at", Float, nullable=False),
    Column("finished_at", Float),
    Column("deadline_at", Float),
    # Recovery reads the unfinished pipelines on every start...
    Index("ix_pipelines_status", "status"),
    # ...and the last start of every root (the anchor of its ticks): MAX over an index.
    Index("ix_pipelines_root_started", "root_task", "started_at"),
)

task_runs = Table(
    "task_runs",
    metadata,
    Column("id", Integer, primary_key=True, autoincrement=True),
    Column("pipeline_run_id", Integer, ForeignKey("pipeline_runs.id"), nullable=False),
    Column("task_id", String(_ID), nullable=False),
    Column("status", String(_STATUS), nullable=False),
    Column("attempt", Integer, nullable=False),
    Column("scheduled_at", Float, nullable=False),
    Column("started_at", Float),
    Column("finished_at", Float),
    Column("duration_sec", Float),  # measured on the monotonic clock
    Column("error", Text),
    Index("ix_runs_task_finished", "task_id", "finished_at"),
    Index("ix_runs_status", "status"),
    # Not in the plan's list, but every pipeline view and the recovery read the runs of
    # one pipeline; without it each of those is a full scan of task_runs.
    Index("ix_runs_pipeline", "pipeline_run_id"),
)

forecast_snapshots = Table(
    "forecast_snapshots",
    metadata,
    Column("id", Integer, primary_key=True, autoincrement=True),
    Column("pipeline_run_id", Integer, ForeignKey("pipeline_runs.id"), nullable=False),
    Column("taken_at", Float, nullable=False),
    Column("progress", Float, nullable=False),  # 0.25 / 0.5 / 0.75
    Column("method", String(_WORD), nullable=False),  # cpm | simulation | montecarlo
    Column("strategy", String(_WORD), nullable=False),  # median | ewma | p90
    Column("predicted_finish_at", Float, nullable=False),
    Index("ix_snapshots_run", "pipeline_run_id"),
)
