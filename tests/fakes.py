"""Test doubles for the core's ports."""

from __future__ import annotations

import asyncio
from typing import Any

from taskflow.core.events import RunFailed, RunSucceeded
from taskflow.core.executor import Job, Outcome

# How many times ``advance`` yields to the event loop after waking sleepers. A woken
# sleeper needs a few hops (future -> asyncio.wait -> sleep_until -> caller -> the task
# it spawns) before the effects are visible; 20 is comfortably above that chain.
SETTLE_ROUNDS = 20


class FakeClock:
    """Manually driven clock: time moves only when a test calls ``advance``.

    Makes time-dependent tests instant and deterministic. Both scales move together:
    ``wall() == wall_offset + now()``. The default offset (a date in 2027) keeps the
    scales visibly different, so a test notices a monotonic value leaking where a
    wall one belongs.
    """

    def __init__(self, t: float = 0.0, wall_offset: float = 1_800_000_000.0) -> None:
        self._now = t
        self._wall_offset = wall_offset
        self._sleepers: list[tuple[float, asyncio.Future[None]]] = []

    def now(self) -> float:
        return self._now

    def wall(self) -> float:
        return self._wall_offset + self._now

    def shift_wall(self, dt: float) -> None:
        """Jump the wall clock by ``dt`` (either sign) without moving monotonic time.

        Simulates an NTP correction or a manual clock change.
        """
        self._wall_offset += dt

    @property
    def sleepers(self) -> int:
        """Number of coroutines currently blocked in ``sleep_until``."""
        return len(self._sleepers)

    async def sleep_until(self, t: float, wakeup: asyncio.Event) -> bool:
        # Same contract as RealClock: an already-set wakeup wins, a past deadline
        # returns at once. Never registering a sleeper with t <= now is also what
        # guarantees that ``advance`` makes progress on every step.
        if wakeup.is_set():
            return True
        if t <= self._now:
            return False

        deadline: asyncio.Future[None] = asyncio.get_running_loop().create_future()
        entry = (t, deadline)
        self._sleepers.append(entry)
        wake_task = asyncio.ensure_future(wakeup.wait())
        try:
            waiters: set[asyncio.Future[Any]] = {deadline, wake_task}
            done, _ = await asyncio.wait(waiters, return_when=asyncio.FIRST_COMPLETED)
        finally:
            wake_task.cancel()
            self._sleepers.remove(entry)
        # If both fired in the same step, report the wakeup: the caller re-evaluates
        # its state, which is always safe; the opposite could hide a new earlier event.
        return wake_task in done

    async def advance(self, dt: float) -> None:
        """Move time forward by ``dt``, stopping at every sleeper deadline on the way.

        Each sleeper therefore observes ``now() == its deadline``, exactly as with a
        real clock, and anything it schedules in between is honoured in order.
        """
        if dt < 0:
            raise ValueError("time cannot go backwards")
        target = self._now + dt
        while True:
            due = [t for t, _ in self._sleepers if t <= target]
            if not due:
                break
            self._now = min(due)
            for t, fut in self._sleepers:
                if t <= self._now and not fut.done():
                    fut.set_result(None)
            await self._settle()
        self._now = target
        await self._settle()

    @staticmethod
    async def _settle() -> None:
        for _ in range(SETTLE_ROUNDS):
            await asyncio.sleep(0)


class FakeRunner:
    """``JobRunner`` whose attempts finish only when the test says so.

    Lets coordinator tests decide the exact order in which tasks succeed or fail,
    without real handlers or timing. One attempt per ``(pipeline_run_id, task_id)``
    can be in flight at a time, which is also what the coordinator guarantees.
    """

    def __init__(self, clock: FakeClock | None = None) -> None:
        self.clock = clock or FakeClock()
        self.started: list[Job] = []
        self.peak = 0
        self._waiting: dict[tuple[int, str], tuple[Job, float, asyncio.Future[Outcome]]] = {}

    @property
    def running(self) -> list[tuple[int, str]]:
        """``(pipeline_run_id, task_id)`` of attempts in flight, sorted."""
        return sorted(self._waiting)

    def started_tasks(self, pipeline_run_id: int | None = None) -> list[str]:
        return [
            job.task_id
            for job in self.started
            if pipeline_run_id is None or job.pipeline_run_id == pipeline_run_id
        ]

    async def execute(self, job: Job) -> Outcome:
        key = (job.pipeline_run_id, job.task_id)
        assert key not in self._waiting, f"{key} started twice at once"
        future: asyncio.Future[Outcome] = asyncio.get_running_loop().create_future()
        self._waiting[key] = (job, self.clock.wall(), future)
        self.started.append(job)
        self.peak = max(self.peak, len(self._waiting))
        try:
            return await future
        finally:
            self._waiting.pop(key, None)

    def succeed(self, task_id: str, pipeline_run_id: int | None = None) -> Job:
        job, started_at, future = self._take(task_id, pipeline_run_id)
        future.set_result(
            RunSucceeded(
                **_ids(job), started_at=started_at, finished_at=self.clock.wall(), duration=1.0
            )
        )
        return job

    def fail(
        self,
        task_id: str,
        pipeline_run_id: int | None = None,
        *,
        retryable: bool = True,
        error: str = "TransientError: boom",
    ) -> Job:
        job, started_at, future = self._take(task_id, pipeline_run_id)
        future.set_result(
            RunFailed(
                **_ids(job),
                started_at=started_at,
                finished_at=self.clock.wall(),
                duration=1.0,
                error=error,
                retryable=retryable,
            )
        )
        return job

    def _take(
        self, task_id: str, pipeline_run_id: int | None
    ) -> tuple[Job, float, asyncio.Future[Outcome]]:
        keys = [
            key for key in self._waiting if key[1] == task_id and pipeline_run_id in (None, key[0])
        ]
        assert len(keys) == 1, f"expected one running {task_id!r}, found {keys}"
        return self._waiting[keys[0]]


def _ids(job: Job) -> dict[str, Any]:
    return {
        "run_id": job.run_id,
        "pipeline_run_id": job.pipeline_run_id,
        "task_id": job.task_id,
        "attempt": job.attempt,
    }
