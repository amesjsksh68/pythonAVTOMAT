"""Service settings from the environment (prefix ``TASKFLOW_``)."""

from __future__ import annotations

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict

from taskflow.core.coordinator import DEFAULT_MAX_ACTIVE_RUNS, DEFAULT_MAX_CONCURRENT


class Settings(BaseSettings):
    """``TASKFLOW_MAX_CONCURRENT=8`` etc. Invalid values fail at startup, not later."""

    model_config = SettingsConfigDict(env_prefix="TASKFLOW_", extra="ignore")

    max_concurrent: int = Field(DEFAULT_MAX_CONCURRENT, ge=1, description="worker slots")
    max_active_runs: int = Field(
        DEFAULT_MAX_ACTIVE_RUNS, ge=1, description="unfinished runs allowed per pipeline"
    )
    retry_seed: int | None = Field(
        None, description="seed for retry jitter; unset = different every start"
    )
    db_path: str = Field(
        "taskflow.db", description="SQLite file; ':memory:' for a throwaway database"
    )
