"""Ports: the only way the core talks to the outside world.

The core depends on these Protocols, never on concrete adapters; implementations are
wired in ``main.py`` (dependency inversion). Structural typing means adapters do not
inherit from anything — a test fake only has to have the right methods.

``RunRepository`` and ``Notifier`` join this module together with the models they
operate on (stages 2-3).
"""

from __future__ import annotations

import asyncio
from typing import Protocol


class Clock(Protocol):
    """Source of time for the core. Two scales, never mixed:

    - ``now()`` — *monotonic* seconds: for sleeping, timeouts and measuring durations
      inside the process. Values are meaningful only relative to each other and do
      not survive a restart, so they are never stored or shown.
    - ``wall()`` — UTC Unix seconds: for everything that is persisted, returned by
      the API or has to survive a restart (``started_at``, ``finished_at``, cron).
    """

    def now(self) -> float:
        """Monotonic time in seconds: sleep, timeouts, durations."""
        ...

    def wall(self) -> float:
        """Wall-clock UTC time in Unix seconds: storage, API, recovery."""
        ...

    async def sleep_until(self, t: float, wakeup: asyncio.Event) -> bool:
        """Sleep until monotonic time ``t`` or until ``wakeup`` is set, whichever comes first.

        Returns ``True`` if woken early by ``wakeup``, ``False`` if ``t`` was reached.
        If ``wakeup`` is already set, returns ``True`` immediately: callers rely on
        this to never miss a wake-up that happened before they started waiting.
        """
        ...
