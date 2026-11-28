-- Taskflow schema (PLAN.md 5.10). Applied on every start; every statement is idempotent.
--
-- Every *_at column is wall-clock UTC Unix seconds (Clock.wall()). Monotonic values are
-- never stored: they mean nothing after a restart. duration_sec is the exception that
-- proves the rule — a *difference* of two monotonic readings, which stays meaningful.
--
-- Deviation from the plan, agreed: pipeline_runs.root_task and task_runs.task_id do NOT
-- reference tasks(id). Run history outlives a deleted definition, and with foreign keys
-- enforced such a reference would make DELETE /tasks/{id} fail for any task that ever
-- ran. The reference that matters for integrity, task_runs -> pipeline_runs, stays.

CREATE TABLE IF NOT EXISTS tasks (
    id         TEXT PRIMARY KEY,
    definition TEXT NOT NULL,             -- TaskDefinition as JSON
    enabled    INTEGER NOT NULL DEFAULT 1,
    created_at REAL NOT NULL
);

CREATE TABLE IF NOT EXISTS pipeline_runs (
    id          INTEGER PRIMARY KEY,
    root_task   TEXT NOT NULL,
    status      TEXT NOT NULL,
    started_at  REAL NOT NULL,
    finished_at REAL,
    deadline_at REAL
);

CREATE TABLE IF NOT EXISTS task_runs (
    id              INTEGER PRIMARY KEY,
    pipeline_run_id INTEGER NOT NULL REFERENCES pipeline_runs(id),
    task_id         TEXT NOT NULL,
    status          TEXT NOT NULL,
    attempt         INTEGER NOT NULL,
    scheduled_at    REAL NOT NULL,
    started_at      REAL,
    finished_at     REAL,
    duration_sec    REAL,                 -- measured on the monotonic clock
    error           TEXT
);

CREATE TABLE IF NOT EXISTS forecast_snapshots (
    id                  INTEGER PRIMARY KEY,
    pipeline_run_id     INTEGER NOT NULL REFERENCES pipeline_runs(id),
    taken_at            REAL NOT NULL,
    progress            REAL NOT NULL,     -- 0.25 / 0.5 / 0.75
    method              TEXT NOT NULL,     -- cpm | simulation | montecarlo
    strategy            TEXT NOT NULL,     -- median | ewma | p90
    predicted_finish_at REAL NOT NULL
);

CREATE INDEX IF NOT EXISTS ix_runs_task_finished ON task_runs(task_id, finished_at);
CREATE INDEX IF NOT EXISTS ix_runs_status ON task_runs(status);
CREATE INDEX IF NOT EXISTS ix_snapshots_run ON forecast_snapshots(pipeline_run_id);
-- Not in the plan's list, but every pipeline view and the recovery read the runs of
-- one pipeline; without it each of those is a full scan of task_runs.
CREATE INDEX IF NOT EXISTS ix_runs_pipeline ON task_runs(pipeline_run_id);
-- Recovery reads the unfinished pipelines on every start...
CREATE INDEX IF NOT EXISTS ix_pipelines_status ON pipeline_runs(status);
-- ...and the last start of every root (the anchor of its ticks): MAX over an index.
CREATE INDEX IF NOT EXISTS ix_pipelines_root_started ON pipeline_runs(root_task, started_at);
