"""Priority policies: which ready task gets a free worker slot first.

A policy is a function ``priority(task_id, ready_seq) -> key``; the dispatcher starts
the ready task with the *smallest* key. ``ready_seq`` is a global counter of the
moment the task became ready, so a policy can fall back to readiness order. Ties on
the key are broken by ``ready_seq`` by the dispatcher and the simulator alike.

The very same function is handed to the forecast simulator (stage 5): a simulator
that schedules differently from the real dispatcher predicts a system that does not
exist (PLAN.md, rule 3.2.6). Keeping the policy a plain callable is what makes sharing
it trivial.

Task ids are globally unique keys here because, by the pipeline rule, a task belongs
to exactly one pipeline; ``Lcpf`` relies on that for its bottom levels.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping

Priority = Callable[[str, int], float]
"""``(task_id, ready_seq) -> key``; smaller keys start first."""


def fifo(task_id: str, ready_seq: int) -> float:
    """First ready, first started: the key is the readiness order itself.

    The fair default: no task waits behind tasks that became ready after it.
    """
    return ready_seq


class Lcpf:
    """Longest Critical Path First: the key is ``-bottom_level(task)``.

    The bottom level is the longest path from the task to the end of its graph,
    the task included (``critical_path.bottom_levels``). With fewer workers than
    ready tasks, starting the one with the most work still queued behind it shortens
    the makespan: a short side branch can wait, the long chain cannot. It is the
    classic list-scheduling heuristic (HLFET); not optimal (that is NP-hard), but
    never worse than 2x the optimum, like any work-conserving list schedule.

    Bottom levels depend on duration *estimates*, which live in the forecast and
    change as history grows. So the policy is an object holding the current levels,
    and the forecaster pushes fresh ones with ``update``. One instance goes to both
    the dispatcher and the simulator, so they always see the same levels: rule 3.2.6
    holds by construction. Monte Carlo also simulates with these estimated levels,
    not with the sampled durations: the real dispatcher cannot know the durations it
    is about to get, so a simulation that does would predict a cleverer system.

    A task without a level (its pipeline has not been seen by the forecaster yet,
    e.g. right after a restart) gets key 0: behind every task with a known level,
    and among themselves in readiness order, i.e. FIFO.

    The key is computed when a task becomes ready; a later ``update`` does not
    reorder tasks already waiting. Levels change slowly, and re-keying the heap on
    every update would cost O(n) for a negligible gain.

    Complexity: a key O(1); ``update`` O(k) for k tasks.
    """

    def __init__(self, levels: Mapping[str, float] | None = None) -> None:
        self._levels: dict[str, float] = dict(levels or {})

    def __call__(self, task_id: str, ready_seq: int) -> float:
        return -self._levels.get(task_id, 0.0)

    def update(self, levels: Mapping[str, float]) -> None:
        """Replace the levels of these tasks; other pipelines' levels stay."""
        self._levels.update(levels)

    def level(self, task_id: str) -> float | None:
        """The current bottom level of ``task_id``, or ``None`` if unknown."""
        return self._levels.get(task_id)


POLICIES = ("fifo", "lcpf")
"""Names accepted by configuration."""
