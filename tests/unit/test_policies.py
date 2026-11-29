"""The lcpf policy: keys, updates, and its effect in the dispatcher and the simulator."""

from taskflow.core.coordinator import ReadyQueue
from taskflow.core.dag import Dag, topo_sort
from taskflow.core.forecast.critical_path import bottom_levels
from taskflow.core.forecast.simulator import simulate
from taskflow.core.policies import Lcpf, Priority, fifo


def test_key_is_minus_the_bottom_level():
    lcpf = Lcpf({"long": 11.0, "short": 1.0})

    assert lcpf("long", 5) == -11.0
    assert lcpf("short", 0) == -1.0


def test_unknown_task_goes_behind_known_ones():
    lcpf = Lcpf({"known": 0.5})

    assert lcpf("unknown", 0) == 0.0
    assert lcpf("known", 1) < lcpf("unknown", 0)
    assert lcpf.level("unknown") is None


def test_update_replaces_given_levels_and_keeps_the_rest():
    lcpf = Lcpf({"a": 1.0, "b": 2.0})

    lcpf.update({"b": 5.0, "c": 3.0})

    assert [lcpf.level(t) for t in "abc"] == [1.0, 5.0, 3.0]


def test_ready_queue_starts_the_longest_remaining_path_first_ties_fifo():
    queue = ReadyQueue(Lcpf({"side": 1.0, "chain": 11.0, "side2": 1.0}))
    for task in ["side", "chain", "side2"]:
        queue.push(1, task)

    assert [queue.pop().task_id for _ in range(3)] == ["chain", "side", "side2"]


# Three roots of 1 s; c has a 10 s child d. Bottom levels: c = 11, d = 10, a = b = 1.
DEPENDS_ON: dict[str, list[str]] = {"a": [], "b": [], "c": [], "d": ["c"]}
DURATIONS = {"a": 1.0, "b": 1.0, "c": 1.0, "d": 10.0}


def _makespan(priority: Priority) -> float:
    dag = Dag.from_dependencies(DEPENDS_ON)
    return simulate(
        dag.children,
        dag.parents,
        2,
        finished_at={},
        running_until={},
        duration=DURATIONS.__getitem__,
        priority=priority,
        now=0.0,
    ).finish_at


def test_lcpf_beats_fifo_when_the_long_chain_is_ready_last():
    # FIFO on 2 workers: a, b at 0; c at 1; d at 2..12. LCPF: c and a at 0; d and b at
    # 1; d ends at 11. One time unit of the critical path no longer waits behind a.
    dag = Dag.from_dependencies(DEPENDS_ON)
    levels = bottom_levels(topo_sort(dag.children), dag.children, DURATIONS.__getitem__)

    assert levels == {"a": 1.0, "b": 1.0, "c": 11.0, "d": 10.0}
    assert _makespan(fifo) == 12.0
    assert _makespan(Lcpf(levels)) == 11.0
