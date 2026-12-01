"""Built-in handlers. Importing this module registers them in ``HANDLERS``.

Each handler classifies its own failures: ``TransientError`` when another attempt may
succeed, ``PermanentError`` when it cannot. Anything else is treated by the executor
as retryable but logged with a traceback, since it is most likely a bug.
"""

from __future__ import annotations

import asyncio
import contextlib
import csv
import io
import logging
import random
from pathlib import Path

import httpx
from pydantic import BaseModel, Field, HttpUrl, ValidationError

from taskflow.config import Settings
from taskflow.core.errors import PermanentError, TransientError
from taskflow.handlers.registry import handler
from taskflow.notify import telegram

logger = logging.getLogger(__name__)

# Handlers are adapters, not core, so a module-level RNG is acceptable here; tests
# replace it via monkeypatch. The core never uses randomness without injection.
_rng = random.Random()


class SleepParams(BaseModel):
    seconds: float = Field(ge=0, description="typical duration")
    jitter: float = Field(
        0.0, ge=0, le=1, description="relative noise: uniform in seconds * [1 - j, 1 + j]"
    )
    outlier_p: float = Field(0.0, ge=0, le=1, description="probability of an outlier run")
    outlier_factor: float = Field(5.0, ge=1, description="an outlier lasts this many times longer")


def sample_duration(params: SleepParams, rng: random.Random) -> float:
    """Duration of one ``sleep`` run: noise around ``seconds`` plus rare outliers.

    Gives the forecast something realistic to learn from: most runs close to typical,
    a few far longer (a slow API, a cold cache). ``jitter <= 1`` keeps it >= 0.
    With the defaults it is exactly ``seconds``, as before.
    """
    duration = params.seconds * rng.uniform(1 - params.jitter, 1 + params.jitter)
    if rng.random() < params.outlier_p:
        duration *= params.outlier_factor
    return duration


@handler("sleep", SleepParams)
async def sleep(params: SleepParams) -> None:
    """Wait ``seconds`` (optionally randomised). For demos of timeouts, parallelism
    and duration forecasts."""
    await asyncio.sleep(sample_duration(params, _rng))


class FlakyParams(BaseModel):
    p: float = Field(0.5, ge=0, le=1, description="probability of failing")
    seconds: float = Field(0.0, ge=0, description="work time before the outcome")


@handler("flaky", FlakyParams)
async def flaky(params: FlakyParams) -> None:
    """Fail with probability ``p`` (as a transient error) — to watch retries work."""
    await asyncio.sleep(params.seconds)
    if _rng.random() < params.p:
        raise TransientError(f"flaky failure (p={params.p})")


class HttpGetParams(BaseModel):
    url: HttpUrl
    timeout: float = Field(10.0, gt=0, description="HTTP timeout, seconds")


def _make_client(timeout: float) -> httpx.AsyncClient:
    """Factory, so tests can substitute a client with ``httpx.MockTransport``."""
    return httpx.AsyncClient(timeout=timeout, follow_redirects=True)


@handler("http_get", HttpGetParams)
async def http_get(params: HttpGetParams) -> dict[str, int]:
    """GET ``url``; returns status code and body size.

    429 and 5xx are transient (the server is overloaded or restarting); other 4xx
    are permanent (wrong URL, no access — retrying sends the same bad request).
    """
    try:
        async with _make_client(params.timeout) as client:
            response = await client.get(str(params.url))
    except httpx.TransportError as exc:
        # Connection refused, DNS failure, timeouts: the network, not the request.
        raise TransientError(f"{type(exc).__name__}: {exc}") from exc

    status = response.status_code
    if status == httpx.codes.TOO_MANY_REQUESTS or status >= httpx.codes.INTERNAL_SERVER_ERROR:
        raise TransientError(f"HTTP {status} from {params.url}")
    if status >= httpx.codes.BAD_REQUEST:
        raise PermanentError(f"HTTP {status} from {params.url}")
    return {"status_code": status, "bytes": len(response.content)}


class SendTelegramParams(BaseModel):
    text: str = Field(min_length=1)
    chat_id: str | None = Field(None, description=f"defaults to ${telegram.CHAT_ENV}")


@handler("send_telegram", SendTelegramParams)
async def send_telegram(params: SendTelegramParams) -> dict[str, str]:
    """Send ``text`` to a Telegram chat.

    The token comes from the settings (``TASKFLOW_TG_TOKEN`` in the environment or
    ``.env``), never from params: params are stored in the database and shown by the
    API. Without a token the text is logged instead — the same fallback the alerts
    use — so the demo pipeline runs on a machine with no bot configured.
    """
    try:
        settings = Settings()
    except ValidationError as exc:
        # Unreachable in the service (it validates the same settings at startup), but
        # retrying cannot fix a bad configuration. Messages only: inputs may be secret.
        raise PermanentError("; ".join(e["msg"] for e in exc.errors())) from None
    if settings.tg_token is None:
        logger.warning(
            "send_telegram without %s, logged instead: %s", telegram.TOKEN_ENV, params.text
        )
        return {"delivered_to": "log"}
    chat_id = params.chat_id or settings.tg_chat_id
    if not chat_id:  # the settings require a chat with a token; kept for the type checker
        raise PermanentError(f"no chat: pass chat_id or set {telegram.CHAT_ENV}")
    token = settings.tg_token.get_secret_value()
    try:
        await telegram.send_message(token, chat_id, params.text)
    except telegram.TelegramError as exc:
        error = TransientError if exc.retryable else PermanentError
        raise error(str(exc)) from None
    return {"delivered_to": "telegram"}


class CsvStatsParams(BaseModel):
    path: str = Field(description="path to a CSV file; must exist and be readable")
    columns: list[str] = Field(
        default_factory=list,
        description="numeric columns to summarise; empty = all numeric columns",
    )


@handler("csv_stats", CsvStatsParams)
async def csv_stats(params: CsvStatsParams) -> dict[str, dict[str, float]]:
    """Read a CSV file and return descriptive stats for numeric columns.

    Runs the CPU-bound parsing in a thread pool via ``asyncio.to_thread`` so it
    does not block the event loop on large files.
    """
    return await asyncio.to_thread(_compute_csv_stats, params.path, params.columns)


def _compute_csv_stats(path: str, columns: list[str]) -> dict[str, dict[str, float]]:
    text = Path(path).read_text(encoding="utf-8-sig")
    reader = csv.DictReader(io.StringIO(text))
    if reader.fieldnames is None:
        raise PermanentError(f"csv_stats: {path!r} is empty or has no header row")

    target = set(columns) if columns else None
    buckets: dict[str, list[float]] = {}
    for row in reader:
        for field, raw in row.items():
            if target is not None and field not in target:
                continue
            if raw is None or raw.strip() == "":
                continue
            with contextlib.suppress(ValueError):
                buckets.setdefault(field, []).append(float(raw))

    if target:
        missing = target - buckets.keys()
        if missing:
            raise PermanentError(f"csv_stats: columns not found or not numeric: {sorted(missing)}")

    result: dict[str, dict[str, float]] = {}
    for col, values in buckets.items():
        n = len(values)
        if n == 0:
            continue
        total = sum(values)
        mean = total / n
        sorted_v = sorted(values)
        median = _median(sorted_v)
        variance = sum((x - mean) ** 2 for x in values) / n
        result[col] = {
            "count": float(n),
            "sum": total,
            "mean": mean,
            "median": median,
            "std": variance**0.5,
            "min": sorted_v[0],
            "max": sorted_v[-1],
        }
    return result


def _median(sorted_v: list[float]) -> float:
    n = len(sorted_v)
    mid = n // 2
    return sorted_v[mid] if n % 2 else (sorted_v[mid - 1] + sorted_v[mid]) / 2
