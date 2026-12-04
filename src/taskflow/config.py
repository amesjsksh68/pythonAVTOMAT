"""Service settings from the environment (prefix ``TASKFLOW_``) and an optional ``.env``.

``.env`` is looked up in the current directory (start the service from the project
root). Real environment variables win over it; a missing file is not an error. See
``.env.example`` for every key.
"""

from __future__ import annotations

from typing import Literal, Self

from pydantic import Field, SecretStr, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

from taskflow.core.coordinator import DEFAULT_MAX_ACTIVE_RUNS, DEFAULT_MAX_CONCURRENT


class Settings(BaseSettings):
    """``TASKFLOW_MAX_CONCURRENT=8`` etc. Invalid values fail at startup, not later."""

    model_config = SettingsConfigDict(
        env_prefix="TASKFLOW_", env_file=".env", env_file_encoding="utf-8", extra="ignore"
    )

    max_concurrent: int = Field(DEFAULT_MAX_CONCURRENT, ge=1, description="worker slots")
    max_active_runs: int = Field(
        DEFAULT_MAX_ACTIVE_RUNS, ge=1, description="unfinished runs allowed per pipeline"
    )
    retry_seed: int | None = Field(
        None, description="seed for retry jitter; unset = different every start"
    )
    policy: Literal["fifo", "lcpf"] = Field(
        "fifo",
        description="which ready task gets a free slot first: fifo (readiness order) | "
        "lcpf (longest remaining critical path); the forecast simulates the same one",
    )
    db_url: str = Field(
        "sqlite+aiosqlite:///taskflow.db",
        description="SQLAlchemy URL with an async driver: sqlite+aiosqlite:///taskflow.db, "
        "sqlite+aiosqlite:///:memory: (throwaway), "
        "postgresql+asyncpg://user:password@host/db (needs the 'postgres' extra)",
    )
    # SecretStr: printed as '**********' in reprs, logs and tracebacks.
    tg_token: SecretStr | None = Field(None, description="Telegram bot token; unset = console")
    tg_chat_id: str | None = Field(None, description="Telegram chat for alerts")

    # -- forecast ---------------------------------------------------------------------

    forecast_strategy: str = Field(
        "median",
        description="duration estimation strategy: median | ewma | p90",
        pattern=r"^(median|ewma|p90)$",
    )
    forecast_ewma_alpha: float = Field(0.3, gt=0, lt=1, description="EWMA smoothing factor")
    forecast_remaining_k: float = Field(
        0.25, gt=0, le=1, description="floor for heuristic remaining estimate (k * estimate)"
    )
    forecast_recovered_margin_sec: float = Field(
        120.0, gt=0, description="SLA: how far below deadline before declaring recovery"
    )
    forecast_renotify_delta_sec: float = Field(
        300.0, gt=0, description="SLA: re-alert when late_by grows by this many seconds"
    )
    forecast_recheck_interval_sec: float = Field(
        60.0,
        gt=0,
        description="SLA: re-forecast active runs this often, so a hanging task is noticed "
        "before it finishes",
    )
    forecast_overrun_factor: float = Field(
        3.0,
        gt=1,
        description="alert when a running task exceeds its longest recorded run and this "
        "many times its median duration",
    )

    forecast_mc_trials: int = Field(
        1000,
        ge=0,
        description="Monte Carlo trials per forecast for p50 / p90 and the probability of "
        "meeting the deadline; 0 turns Monte Carlo off",
    )

    @model_validator(mode="after")
    def _token_needs_a_chat(self) -> Self:
        if self.tg_token is not None and not self.tg_chat_id:
            raise ValueError("TASKFLOW_TG_TOKEN is set but TASKFLOW_TG_CHAT_ID is not")
        return self
