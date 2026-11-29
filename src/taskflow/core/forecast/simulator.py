"""Discrete-event simulation of a DAG with a worker limit (PLAN.md 5.9.4).

Time jumps from event to event (task completions), not tick by tick, so the
loop runs in O((V + E) log V) regardless of wall-clock durations.

Work-conserving invariant: at every step, either all workers are busy or
the ready queue is empty.  ``fill()`` maintains this: it fills every free slot
before the next completion event is popped.

The same ``priority`` function used by the real dispatcher must be passed here
(PLAN.md 3.2.6).  Using a different ordering predicts a system that does not
exist.  Ties on the policy key are broken the same way as in the dispatcher's
``ReadyItem`` too: by the order in which tasks became ready, never by name.
With ``fifo`` the key is unique and ties never happen; with ``lcpf`` two tasks
with equal bottom levels are common, and breaking that tie differently would
make the simulator schedule another system again.
"""

from __future__ import annotations

import heapq
import itertools
from collections.abc import Callable, Collection, Mapping
from dataclasses import dataclass, field


@dataclass(frozen=True)
class SimulationResult:
    finish_at: float
    finish_times: dict[str, float] = field(default_factory=dict)


def simulate(
    children: Mapping[str, Collection[str]],
    parents: Mapping[str, Collection[str]],
    workers: int,
    *,
    finished_at: Mapping[str, float],
    running_until: Mapping[str, float],
    duration: Callable[[str], float],
    priority: Callable[[str, int], float],
    now: float,
) -> SimulationResult:
    """Simulate the remaining pipeline execution with ``workers`` worker slots.

    ``finished_at``: tasks that are already done, with their wall-time finish.
    ``running_until``: tasks currently running, with their estimated finish time.
    ``duration``: callable returning the estimated duration for a pending task.
    ``priority``: same function as the real dispatcher (PLAN.md 3.2.6).
    ``now``: current wall time (the simulation starts here).

    The result's ``finish_at`` is always >= the critical-path lower bound
    (the simulator respects the worker limit; CPM ignores it).
    """
    event_seq = itertools.count()
    ready_seq = itertools.count()

    finish: dict[str, float] = dict(finished_at)
    events: list[tuple[float, int, str]] = []

    for v, until in running_until.items():
        heapq.heappush(events, (until, next(event_seq), v))

    pending = {v for v in children if v not in finish and v not in running_until}
    left: dict[str, int] = {v: sum(1 for p in parents[v] if p not in finish) for v in pending}

    # Initially ready: pending tasks whose all parents have finished.
    # (priority key, readiness seq, task): seq is unique, so the task id is never
    # compared and ties go to the task that became ready first, as in ReadyItem.
    ready: list[tuple[float, int, str]] = []

    def make_ready(v: str) -> None:
        seq = next(ready_seq)
        heapq.heappush(ready, (priority(v, seq), seq, v))

    for v in sorted(left):  # sorted for determinism
        if left[v] == 0:
            make_ready(v)

    busy = len(running_until)
    t = now

    def fill() -> None:
        nonlocal busy
        while ready and busy < workers:
            _, _, v = heapq.heappop(ready)
            heapq.heappush(events, (t + duration(v), next(event_seq), v))
            busy += 1

    while ready or events:
        fill()  # all free slots, before advancing the clock

        if not events:
            break

        t, _, v = heapq.heappop(events)
        busy -= 1
        finish[v] = t
        # The freed slot goes to an already-ready task *before* the children of v
        # become ready, because that is what the dispatcher does: it refills the slot
        # the moment the attempt ends and handles the outcome (which readies the
        # children) only afterwards, so a slot never idles during the repository
        # writes in between (Coordinator._run_attempt). Readying the children first
        # here would let a high-priority child win a slot it cannot win for real.
        # Under fifo the order is the same either way: children are always younger
        # than the tasks already waiting.
        fill()

        for c in sorted(children[v]):  # sorted for determinism
            if c in left:
                left[c] -= 1
                if left[c] == 0:
                    make_ready(c)

    return SimulationResult(finish_at=t, finish_times=finish)
