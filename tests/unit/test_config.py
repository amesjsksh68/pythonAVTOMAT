"""Settings come from the environment and from ``.env`` in the current directory."""

from __future__ import annotations

import re
from pathlib import Path

import pytest

from taskflow.config import Settings

ROOT = Path(__file__).parents[2]


@pytest.fixture
def env_file(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> Path:
    """Turn ``.env`` reading back on (the autouse fixture disables it) in a clean dir."""
    monkeypatch.setitem(Settings.model_config, "env_file", ".env")
    monkeypatch.chdir(tmp_path)
    return tmp_path / ".env"


def test_dotenv_is_read(env_file: Path) -> None:
    env_file.write_text("TASKFLOW_MAX_CONCURRENT=6\nTASKFLOW_POLICY=lcpf\n", encoding="utf-8")

    settings = Settings()

    assert (settings.max_concurrent, settings.policy) == (6, "lcpf")


def test_environment_wins_over_dotenv(env_file: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    env_file.write_text("TASKFLOW_MAX_CONCURRENT=6\n", encoding="utf-8")
    monkeypatch.setenv("TASKFLOW_MAX_CONCURRENT", "2")

    assert Settings().max_concurrent == 2


def test_missing_dotenv_is_fine(env_file: Path) -> None:
    assert not env_file.exists()
    assert Settings().max_concurrent >= 1


def test_invalid_dotenv_value_fails_at_startup(env_file: Path) -> None:
    env_file.write_text("TASKFLOW_MAX_CONCURRENT=0\n", encoding="utf-8")

    with pytest.raises(ValueError, match="max_concurrent"):
        Settings()


def test_tests_ignore_the_developers_dotenv(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    (tmp_path / ".env").write_text("TASKFLOW_TG_TOKEN=real\n", encoding="utf-8")
    monkeypatch.chdir(tmp_path)

    assert Settings().tg_token is None


def test_example_lists_every_setting() -> None:
    text = (ROOT / ".env.example").read_text(encoding="utf-8")
    keys = set(re.findall(r"^# (TASKFLOW_[A-Z_]+)=", text, flags=re.MULTILINE))
    assert keys == {f"TASKFLOW_{name.upper()}" for name in Settings.model_fields}
