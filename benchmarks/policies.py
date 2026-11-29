"""Makespan of FIFO vs LCPF on synthetic DAGs (PLAN.md, stage 6).

Both policies run through the forecast simulator, which replays the real dispatcher
(same priority function, same tie-breaking, a freed slot refilled before the children
of the finished task become ready). So this measures what the service would do, not
an idealised list scheduler.

Three policies:

- ``fifo``        — readiness order (the default);
- ``lcpf``        — bottom levels computed from the true durations: the best LCPF can do;
- ``lcpf~noisy``  — bottom levels from *estimates* (true duration x log-normal noise):
  what the service really has, since the dispatcher cannot know durations in advance.

Makespans are divided by the lower bound ``max(CPM, total work / workers)``: no
schedule can beat either, so 1.00 is "provably optimal" and the excess over 1.00 is
the most any policy could still gain.

Two DAG shapes:

- ``random``  — G(n, p) on ranked nodes (edges only forward, so acyclic);
- ``chains``  — one root fanning out to a few long chains and many short independent
  tasks: the textbook case where readiness order buries the chains behind short work.

Usage::

    uv run python -m benchmarks.policies              # 300 DAGs per cell + chart
    uv run python -m benchmarks.policies --dags 50 --no-plot
"""

from __future__ import annotations

import argparse
import random
import statistics
import sys
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

# Allow ``python -m benchmarks.policies`` from the repo root.
sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from taskflow.core.dag import Dag, topo_sort
from taskflow.core.forecast.critical_path import bottom_levels, critical_path
from taskflow.core.forecast.simulator import simulate
from taskflow.core.policies import Lcpf, Priority, fifo

WORKERS = (2, 4, 8)
POLICIES = ("fifo", "lcpf", "lcpf~noisy")
DEFAULT_DAGS = 300
ESTIMATE_NOISE = 0.5
"""Sigma of the log-normal estimate error: estimates are off by ~1.6x either way at 1 sigma."""

Durations = dict[str, float]


def _duration(rng: random.Random) -> float:
    # Log-normal: mostly short tasks, a few long ones, like real pipelines.
    return rng.lognormvariate(0.0, 1.0)


def random_dag(rng: random.Random, n: int = 40, p: float = 0.08) -> tuple[Dag, Durations]:
    names = [f"t{i}" for i in range(n)]
    depends_on: dict[str, list[str]] = {name: [] for name in names}
    for j in range(n):
        for i in range(j):
            if rng.random() < p:
                depends_on[names[j]].append(names[i])
    return Dag.from_dependencies(depends_on), {v: _duration(rng) for v in names}


def chains_dag(rng: random.Random) -> tuple[Dag, Durations]:
    depends_on: dict[str, list[str]] = {"root": []}
    for c in range(rng.randint(2, 4)):
        previous = "root"
        for k in range(rng.randint(4, 10)):
            name = f"c{c}_{k}"
            depends_on[name] = [previous]
            previous = name
    for s in range(rng.randint(15, 30)):
        depends_on[f"s{s}"] = ["root"]
    durations = {v: _duration(rng) for v in depends_on}
    durations["root"] = 0.1
    return Dag.from_dependencies(depends_on), durations


SHAPES: dict[str, Callable[[random.Random], tuple[Dag, Durations]]] = {
    "random": random_dag,
    "chains": chains_dag,
}


def make_policy(name: str, dag: Dag, durations: Durations, rng: random.Random) -> Priority:
    if name == "fifo":
        return fifo
    estimates = durations
    if name == "lcpf~noisy":
        estimates = {v: d * rng.lognormvariate(0.0, ESTIMATE_NOISE) for v, d in durations.items()}
    return Lcpf(bottom_levels(topo_sort(dag.children), dag.children, estimates.__getitem__))


def makespan(dag: Dag, durations: Durations, workers: int, priority: Priority) -> float:
    return simulate(
        dag.children,
        dag.parents,
        workers,
        finished_at={},
        running_until={},
        duration=durations.__getitem__,
        priority=priority,
        now=0.0,
    ).finish_at


def lower_bound(dag: Dag, durations: Durations, workers: int) -> float:
    order = topo_sort(dag.children)
    cpm = critical_path(order, dag.children, dag.parents, durations.__getitem__, 0.0).finish_at
    return max(cpm, sum(durations.values()) / workers)


@dataclass(frozen=True)
class Cell:
    shape: str
    workers: int
    ratio: dict[str, float]
    """policy -> mean makespan / lower bound."""
    lcpf_wins: float
    lcpf_losses: float
    """Share of DAGs where lcpf (true levels) is strictly better / worse than fifo."""


def run_cell(shape: str, workers: int, n_dags: int, seed: int = 0) -> Cell:
    rng = random.Random(f"{shape}-{workers}-{seed}")
    ratios: dict[str, list[float]] = {p: [] for p in POLICIES}
    wins = losses = 0
    for _ in range(n_dags):
        dag, durations = SHAPES[shape](rng)
        bound = lower_bound(dag, durations, workers)
        spans = {
            p: makespan(dag, durations, workers, make_policy(p, dag, durations, rng))
            for p in POLICIES
        }
        for p in POLICIES:
            ratios[p].append(spans[p] / bound)
        # A relative epsilon: equal schedules can differ in the last float bit.
        eps = 1e-9 * bound
        wins += spans["lcpf"] < spans["fifo"] - eps
        losses += spans["lcpf"] > spans["fifo"] + eps
    return Cell(
        shape,
        workers,
        {p: statistics.fmean(r) for p, r in ratios.items()},
        wins / n_dags,
        losses / n_dags,
    )


def run_all(n_dags: int) -> list[Cell]:
    return [run_cell(shape, w, n_dags) for shape in SHAPES for w in WORKERS]


def print_table(cells: list[Cell], n_dags: int) -> None:
    print(f"\nmean makespan / lower bound, {n_dags} DAGs per row (1.00 = provably optimal)\n")
    print("| shape | workers | " + " | ".join(POLICIES) + " | lcpf better | lcpf worse |")
    print("|---|---:|" + "---:|" * (len(POLICIES) + 2))
    for c in cells:
        ratios = " | ".join(f"{c.ratio[p]:.3f}" for p in POLICIES)
        print(f"| {c.shape} | {c.workers} | {ratios} | {c.lcpf_wins:.0%} | {c.lcpf_losses:.0%} |")


def plot(cells: list[Cell], out_dir: Path | None = None) -> Path:
    from benchmarks.plotting import RESULTS_DIR, line_chart, new_figure, save

    fig, axes = new_figure(ncols=len(SHAPES))
    for ax, shape in zip(axes, SHAPES, strict=True):
        series = {
            p: [(float(c.workers), c.ratio[p]) for c in cells if c.shape == shape] for p in POLICIES
        }
        line_chart(
            ax,
            series,
            title=f"{shape} DAGs: makespan / lower bound",
            xlabel="workers",
            ylabel="mean ratio (1.0 = optimal)",
            log=False,
        )
        ax.set_xticks(list(WORKERS))
    return save(fig, "policies_makespan.png", out_dir or RESULTS_DIR)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="FIFO vs LCPF makespan benchmark")
    parser.add_argument("--dags", type=int, default=DEFAULT_DAGS, help="DAGs per cell")
    parser.add_argument("--no-plot", action="store_true", help="print the table only")
    args = parser.parse_args(argv)

    cells = run_all(args.dags)
    print_table(cells, args.dags)
    if not args.no_plot:
        print(f"chart: {plot(cells)}")


if __name__ == "__main__":
    main()
