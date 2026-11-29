"""Shared chart style for the benchmark PNGs embedded in the README.

matplotlib is a dev dependency (PLAN.md section 2) and is imported lazily, so the
benchmarks still print their tables where it is missing.

Style: one value axis per chart (two measures become two charts side by side), series
colors in a fixed order from a colorblind-checked palette, every series labelled at its
line end as well as in the legend, so identity never rests on color alone.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

RESULTS_DIR = Path(__file__).parent / "results"

# Fixed order: series i always gets SERIES[i]; colors follow the series, not its rank.
SERIES = ("#257de0", "#f47230", "#00b894")
TEXT = "#191919"
TEXT_SECONDARY = "#666666"
GRID = "#e5e5e5"
SURFACE = "#ffffff"

Points = Sequence[tuple[float, float]]


def new_figure(ncols: int = 1) -> tuple[Any, list[Any]]:
    import matplotlib

    matplotlib.use("Agg")  # files only, no window
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, ncols, figsize=(6.4 * ncols, 4.2), facecolor=SURFACE)
    return fig, list(axes) if ncols > 1 else [axes]


def line_chart(
    ax: Any,
    series: Mapping[str, Points],
    *,
    title: str,
    xlabel: str,
    ylabel: str,
    log: bool = True,
) -> None:
    """Draw ``series`` (name -> points) on ``ax`` with markers and end labels."""
    ends: list[tuple[str, float, float]] = []
    for i, (name, points) in enumerate(series.items()):
        if not points:
            continue
        xs, ys = zip(*points, strict=True)
        color = SERIES[i % len(SERIES)]
        ax.plot(xs, ys, color=color, linewidth=2, marker="o", markersize=7, label=name)
        ends.append((name, xs[-1], ys[-1]))
    if log:
        ax.set_xscale("log")
        ax.set_yscale("log")
    ax.set_title(title, loc="left", fontsize=11, color=TEXT)
    ax.set_xlabel(xlabel, color=TEXT_SECONDARY)
    ax.set_ylabel(ylabel, color=TEXT_SECONDARY)
    ax.grid(True, which="major", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(GRID)
    ax.tick_params(colors=TEXT_SECONDARY, labelsize=9)
    ax.margins(x=0.18)  # room for the end labels
    ax.legend(frameon=False, fontsize=9, labelcolor=TEXT)
    _end_labels(ax, ends)


LABEL_GAP_PX = 13


def _end_labels(ax: Any, ends: list[tuple[str, float, float]]) -> None:
    """Label each series just right of its last point, in text ink (not the series
    color), pushing labels apart vertically where lines end close together."""
    if not ends:
        return
    ax.figure.canvas.draw()  # fix the axis limits, so data -> pixel is final
    to_px = ax.transData.transform
    placed = sorted(((to_px((x, y))[1], name, x, y) for name, x, y in ends))
    previous: float | None = None
    for y_px, name, x, y in placed:
        target = y_px if previous is None else max(y_px, previous + LABEL_GAP_PX)
        previous = target
        ax.annotate(
            name,
            (x, y),
            xytext=(10, target - y_px),
            textcoords="offset pixels",
            va="center",
            fontsize=9,
            color=TEXT,
        )


def save(fig: Any, name: str, out_dir: Path = RESULTS_DIR) -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / name
    fig.tight_layout()
    fig.savefig(path, dpi=120, facecolor=SURFACE)
    import matplotlib.pyplot as plt

    plt.close(fig)
    return path
