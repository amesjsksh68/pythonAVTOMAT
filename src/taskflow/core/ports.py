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
    """Source of time for the core.

    Time is a plain ``float`` of seconds on a *monotonic* scale: values are only
    meaningful relative to each other, never as wall-clock dates.
    """

    def now(self) -> float:
        """Current time in seconds."""
        ...

    async def sleep_until(self, t: float, wakeup: asyncio.Event) -> bool:
        """Sleep until time ``t`` or until ``wakeup`` is set, whichever comes first.

        Returns ``True`` if woken early by ``wakeup``, ``False`` if ``t`` was reached.
        If ``wakeup`` is already set, returns ``True`` immediately: callers rely on
        this to never miss a wake-up that happened before they started waiting.
        """
        ...
