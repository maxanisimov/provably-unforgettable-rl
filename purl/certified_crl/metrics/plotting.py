"""Optional figures: forgetting curves, retention-margin curves, learning curves and certified-bound plots.

Every figure is a set of small multiples, one panel per method (so no colour is assigned to a method), with one line
per task. Task colours follow the fixed categorical order of the dataviz reference palette (slots 1-8, validated:
adjacent CVD dE >= 9.1 and normal-vision dE >= 19.6 for the first five). Three of those colours sit below 3:1
contrast on white, so each figure has a legend and, for up to four tasks, direct labels, and its numbers are in the
report's CSV files. Sequences with more than eight tasks plot the mean over tasks only. Curves are means over seeds;
learning curves of seeds with different checkpoints are interpolated linearly onto the first seed's checkpoints
(CORA aligns its runs the same way), never extrapolated beyond a seed's own checkpoints.
"""

from __future__ import annotations

import math
import warnings
from pathlib import Path

import numpy as np

TASK_COLORS = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#4a3aa7", "#e34948"]
INK, SECONDARY, MUTED, GRID, BASELINE = "#0b0b0b", "#52514e", "#898781", "#e1e0d9", "#c3c2b7"
GROUP_SUFFIX = {"shared": "", "task-specific": " (task-specific)", "joint": " (joint oracle)"}


def _pyplot():
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update({"font.size": 8, "axes.edgecolor": BASELINE, "axes.labelcolor": SECONDARY,
                         "xtick.color": MUTED, "ytick.color": MUTED, "axes.spines.top": False,
                         "axes.spines.right": False, "axes.titlesize": 8, "axes.titlecolor": INK,
                         "legend.frameon": False})
    return plt


def _grid(plt, n: int, sharey: bool = True):
    ncol = min(4, n)
    nrow = math.ceil(n / ncol)
    fig, axes = plt.subplots(nrow, ncol, figsize=(2.6 * ncol + 0.4, 2.0 * nrow + 0.7), squeeze=False,
                             sharex=True, sharey=sharey)
    for ax in axes.flat[n:]:
        ax.axis("off")
    return fig, axes


def _label_bottom(axes, n: int, xlabel: str) -> None:
    """x tick labels and label on the lowest visible panel of every column (sharex hides them elsewhere)."""
    nrow, ncol = axes.shape
    for c in range(ncol):
        rows = [r for r in range(nrow) if r * ncol + c < n]
        if rows:
            ax = axes[rows[-1], c]
            ax.xaxis.set_tick_params(labelbottom=True)
            ax.set_xlabel(xlabel)


def _style(ax) -> None:
    ax.grid(axis="y", color=GRID, lw=0.6)
    ax.set_axisbelow(True)


def _direct_labels(ax, ends: list[tuple[float, float, str]]) -> None:
    """Task labels 4 pt right of the line ends in secondary ink, pushed apart to 8% of the y-range. Call after every
    panel is drawn, so shared y-limits are final."""
    if not ends:
        return
    from matplotlib.transforms import offset_copy

    lo, hi = ax.get_ylim()
    gap = 0.08 * (hi - lo)
    shifted = offset_copy(ax.transData, fig=ax.figure, x=4, units="points")
    ends = sorted(ends, key=lambda e: e[1])
    placed: list[float] = []
    for _, y, _ in ends:  # push up from the lowest label
        placed.append(max([y] + [p + gap for p in placed[-1:]]))
    if placed and placed[-1] > hi - 0.5 * gap:  # overflow: push down from the top, staying inside the axes
        placed[-1] = hi - 0.5 * gap
        for j in range(len(placed) - 2, -1, -1):
            placed[j] = min(placed[j], placed[j + 1] - gap)
    for (x, _, text), y_text in zip(ends, placed):
        ax.text(x, y_text, text, transform=shifted, va="center", fontsize=7, color=SECONDARY, clip_on=False)


def _task_lines(ax, x: np.ndarray, Y: np.ndarray, names: list[str], marker: bool = True) -> list:
    """One line per task; returns the line ends to label (empty when there are more than four tasks)."""
    K = Y.shape[1]
    if K > len(TASK_COLORS):
        ax.plot(x, np.nanmean(Y, axis=1), color=INK, lw=1.5, label="mean over tasks")
        return []
    ends = []
    for i in range(K):
        y = Y[:, i]
        if not np.isfinite(y).any():
            continue
        ax.plot(x, y, color=TASK_COLORS[i], lw=1.5, marker="o" if marker else None, ms=3.5, label=names[i],
                markeredgecolor="white", markeredgewidth=0.6)
        last = np.flatnonzero(np.isfinite(y))[-1]
        ends.append((x[last], y[last], names[i]))
    return ends if K <= 4 else []


def _save(plt, fig, out_dir: Path, name: str, handles_from) -> str:
    handles, labels = handles_from.get_legend_handles_labels()
    if handles:
        fig.legend(handles, labels, loc="upper center", ncol=min(len(labels), 8), fontsize=7,
                   bbox_to_anchor=(0.5, 1.0))
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    for ext in ("png", "pdf"):
        fig.savefig(out_dir / f"{name}.{ext}", dpi=200)
    plt.close(fig)
    return name


def _mean_matrix(runs, key: str) -> np.ndarray | None:
    mats = [s.matrices[key] for s in runs if key in s.matrices]
    if not mats:
        return None
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)  # all-NaN cells (e.g. forgetting above the diagonal)
        return np.nanmean(np.stack(mats), axis=0)


def stage_task_curves(out_dir: Path, summaries: dict, groups: dict, key: str, name: str, ylabel: str,
                      zero_line: str | None = None) -> list[str]:
    """Panel per method: mean over seeds of ``matrices[key][k, i]`` against stage ``k``, one line per task."""
    plt = _pyplot()
    methods = [m for m, runs in summaries.items() if _mean_matrix(runs, key) is not None]
    if not methods:
        return []
    fig, axes = _grid(plt, len(methods))
    first_ax = None
    labels = []
    for ax, method in zip(axes.flat, methods):
        M = _mean_matrix(summaries[method], key)
        names = [f"T{i + 1}" for i in range(M.shape[1])]
        stages = np.arange(1, M.shape[0] + 1)
        _style(ax)
        if zero_line:
            ax.axhline(0.0, color=SECONDARY, lw=0.8, ls=(0, (3, 2)))
        labels.append((ax, _task_lines(ax, stages, M, names)))
        ax.set_title(method + GROUP_SUFFIX.get(groups.get(method, "shared"), ""), loc="left")
        ax.set_xticks(stages)
        first_ax = first_ax or ax
    _label_bottom(axes, len(methods), "After training task k")
    for ax, ends in labels:
        _direct_labels(ax, ends)
    for ax in axes[:, 0]:
        ax.set_ylabel(ylabel)
    if zero_line:
        fig.text(0.01, 0.005, zero_line, fontsize=7, color=MUTED)
    return [_save(plt, fig, out_dir, name, first_ax)]


def learning_curves(out_dir: Path, summaries: dict, groups: dict) -> list[str]:
    """Panel per method: mean over seeds of every task's return against cumulative environment interactions."""
    plt = _pyplot()
    methods = [m for m, runs in summaries.items() if any("curve" in s.matrices for s in runs)]
    if not methods:
        return []
    fig, axes = _grid(plt, len(methods))
    first_ax = None
    labels = []
    for ax, method in zip(axes.flat, methods):
        curves = [s.matrices["curve"] for s in summaries[method] if "curve" in s.matrices]
        x = np.asarray(curves[0]["interactions"], dtype=float)
        stacked = []
        for c in curves:
            cx, cy = np.asarray(c["interactions"], dtype=float), np.asarray(c["returns"], dtype=float)
            if cx.shape == x.shape and np.array_equal(cx, x):
                stacked.append(cy)
            else:
                stacked.append(np.stack([np.interp(x, cx, cy[:, i], left=np.nan, right=np.nan)
                                         for i in range(cy.shape[1])], axis=1))  # no extrapolation
        Y = np.nanmean(np.stack(stacked), axis=0)
        task = np.asarray(curves[0]["training_task"])
        _style(ax)
        for boundary in x[:-1][np.diff(task) > 0]:  # the last checkpoint of each task (its stage boundary)
            ax.axvline(boundary / 1e6, color=GRID, lw=0.8, zorder=0)
        labels.append((ax, _task_lines(ax, x / 1e6, Y, [f"T{i + 1}" for i in range(Y.shape[1])], marker=False)))
        ax.set_title(method + GROUP_SUFFIX.get(groups.get(method, "shared"), ""), loc="left")
        first_ax = first_ax or ax
    _label_bottom(axes, len(methods), "Environment interactions (M), tasks in order")
    for ax, ends in labels:
        _direct_labels(ax, ends)
    for ax in axes[:, 0]:
        ax.set_ylabel("Return")
    return [_save(plt, fig, out_dir, "learning_curves", first_ax)]


def certificate_gaps(out_dir: Path, summaries: dict, groups: dict) -> list[str]:
    """Panel per certified method: the final policy's certificate gap ``R[K-1, i] - L[K-1, i]`` per task, one dot per
    seed (jittered) and a bar at the mean. 0 (dashed) is the certified bound; a dot below it would be a coverage
    failure."""
    plt = _pyplot()
    methods = [m for m, runs in summaries.items() if any("lower_bounds" in s.matrices for s in runs)]
    if not methods:
        return []
    fig, axes = _grid(plt, len(methods), sharey=False)
    rng = np.random.default_rng(0)
    for ax, method in zip(axes.flat, methods):
        runs = [s for s in summaries[method] if "lower_bounds" in s.matrices]
        gaps = np.stack([s.matrices["returns"][-1] - s.matrices["lower_bounds"][-1] for s in runs])
        K = gaps.shape[1]
        x = np.arange(1, K + 1)
        _style(ax)
        ax.axhline(0.0, color=SECONDARY, lw=0.8, ls=(0, (3, 2)))
        for i in range(K):
            g = gaps[:, i][np.isfinite(gaps[:, i])]
            if not g.size:
                continue
            ax.scatter(x[i] + rng.uniform(-0.15, 0.15, g.size), g, s=14, color=TASK_COLORS[0], alpha=0.8,
                       edgecolors="white", linewidths=0.5, zorder=3)
            ax.hlines(g.mean(), x[i] - 0.28, x[i] + 0.28, color=INK, lw=1.6, zorder=4)
        ax.set_xticks(x, [f"T{i}" for i in x])
        ax.set_title(method + GROUP_SUFFIX.get(groups.get(method, "shared"), ""), loc="left")
        ax.set_ylabel("Final return − certified bound")
    fig.text(0.01, 0.005, "Dots: seeds. Bar: mean over seeds.\nDashed: the certified bound (gap 0).", fontsize=7,
             color=MUTED)
    fig.tight_layout(rect=(0, 0.07, 1, 1))
    for ext in ("png", "pdf"):
        fig.savefig(out_dir / f"certificate_gaps.{ext}", dpi=200)
    plt.close(fig)
    return ["certificate_gaps"]


def report_figures(out_dir: Path, summaries: dict, groups: dict) -> list[str]:
    """All figures the summaries support; returns the written names (``<name>.png`` and ``.pdf``)."""
    out_dir.mkdir(parents=True, exist_ok=True)
    sequential = {m: runs for m, runs in summaries.items() if groups.get(m) != "joint"}
    written = stage_task_curves(out_dir, sequential, groups, "forgetting", "forgetting_curves",
                                "Forgetting (peak − current)")
    written += stage_task_curves(out_dir, sequential, groups, "retention_margins", "retention_margin_curves",
                                 "Return − threshold", zero_line="Means over seeds. Dashed: the retention threshold "
                                                                 "(margin 0). A mean above it can hide seeds below it; "
                                                                 "the tables count per-seed violations.")
    written += learning_curves(out_dir, sequential, groups)
    written += certificate_gaps(out_dir, summaries, groups)
    return written
