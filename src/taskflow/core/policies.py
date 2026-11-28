"""Priority policies: which ready task gets a free worker slot first.

A policy is a function ``priority(task_id, ready_seq) -> key``; the dispatcher starts
the ready task with the *smallest* key. ``ready_seq`` is a global counter of the
moment the task became ready, so a policy can fall back to readiness order.

The very same function is handed to the forecast simulator (stage 5): a simulator
that schedules differently from the real dispatcher predicts a system that does not
exist (PLAN.md, rule 3.2.6). Keeping the policy a plain pure function is what makes
sharing it trivial.

Task ids are globally unique keys here because, by the pipeline rule, a task belongs
to exactly one pipeline; ``lcpf`` (stage 6) will rely on that for bottom levels.
"""

from __future__ import annotations

from collections.abc import Callable

Priority = Callable[[str, int], float]
"""``(task_id, ready_seq) -> key``; smaller keys start first."""


def fifo(task_id: str, ready_seq: int) -> float:
    """First ready, first started: the key is the readiness order itself.

    The fair default: no task waits behind tasks that became ready after it.
    """
    return ready_seq
