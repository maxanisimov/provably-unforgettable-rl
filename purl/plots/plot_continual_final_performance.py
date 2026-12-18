#!/usr/bin/env python3
"""AAAI-style bar chart: return of the final policy (after the whole task sequence) on every task and on average,
per method, with the certified lower bound of certified retention.

    python plot_continual_final_performance.py [--sequences frozenlake mountaincar cartpole acrobot]

One panel per sequence. Bars: exact expected discounted return of each method's final greedy policy on each task,
mean ± s.e. over 10 seeds; "Mean" averages over the tasks per seed first. The black segment on each of our bars is
its certified lower bound (mean over seeds; "Mean" = mean of the per-task bounds). For FrozenLake the bounds hold
jointly with probability 0.95 (confidence sets of the unknown model); for the known-model sequences they are exact,
and the last task's bound is the final actor's own certificate, i.e. its return (see continual_figure_data.py).
A method without runs on a sequence keeps its slot, marked by a grey cross at zero ("Not run").

--bounds confidence (output suffix _confidence) draws our bounds under unknown dynamics everywhere: the robust value
over the certified region and over a confidence set from 1M transitions per task (continual_figure_data.load_rows),
with a dotted line at the worst possible return of each known-model sequence, where a bound carries no information.

Colours (user choice 2026-11-10): ours blue, solid; fine-tuning orange, EWC aqua, LwF yellow, CLEAR magenta, GEM
green, A-GEM violet, all hatched. AAAI format: the combined 2 x 2 figure is saved at the text width (7.0 x 3.8 in,
figure*), each single-sequence figure at the column width (3.3125 x 2.5 in), so neither needs scaling; fonts 8 / 7 pt,
STIX (Times) embedded as TrueType. Reads stage_returns_<sequence>.csv and writes
final_performance_<all|sequence>.{pdf,png} next to it.
"""

from __future__ import annotations

import argparse
import math
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib import patheffects  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from purl.plots import continual_figure_data as D  # noqa: E402

plt.rcParams.update(D.RC_PARAMS)


def task_label(name: str) -> str:
    return f"Task {name[4:]}" if name.startswith("task") else name.replace("_", " ")


def final_tables(rows: list[dict]) -> tuple[list[str], dict[str, tuple[np.ndarray, np.ndarray]]]:
    """Task names and, per method, [seeds, K + 1] final returns and bounds (last column: mean over tasks)."""
    names = list(dict.fromkeys(t for _, t in sorted({(r["task_index"], r["task"]) for r in rows})))
    K = len(names)
    out = {}
    for method in D.METHODS:
        final = [r for r in rows if r["method"] == method and r["stage"] == K - 1]
        if not final:
            continue
        seeds = sorted({r["seed"] for r in final})
        R = np.array([[next(r["return"] for r in final if r["seed"] == s and r["task_index"] == i)
                       for i in range(K)] for s in seeds])
        B = np.array([[next(r["bound"] for r in final if r["seed"] == s and r["task_index"] == i)
                       for i in range(K)] for s in seeds])
        out[method] = (np.column_stack([R, R.mean(1)]), np.column_stack([B, B.mean(1)]))
    return names, out


def panel(ax, seq: str, rows: list[dict], letter: str | None = None, floor: bool = False) -> bool:
    """Draw one sequence (with the worst-return line if `floor`); returns whether a method was missing."""
    names, tables = final_tables(rows)
    K1 = len(names) + 1
    n = len(D.METHODS)
    width = 0.8 / n
    pos = np.arange(K1) + np.r_[np.zeros(K1 - 1), 0.3]
    offsets = (np.arange(n) - (n - 1) / 2) * width
    all_values = [v for R, B in tables.values() for v in np.r_[R.mean(0), B.mean(0)] if v == v]
    if floor and D.WORST_RETURN[seq] < 0:
        all_values.append(D.WORST_RETURN[seq])
        ax.axhline(D.WORST_RETURN[seq], color=D.MUTED, lw=0.8, ls=(0, (1, 1.5)), zorder=3)
    negative = max(all_values) <= 0
    for method, off in zip(D.METHODS, offsets):
        if method not in tables:
            ax.plot(pos + off, np.zeros(K1), ls="none", marker="x", ms=3.2, mew=0.7, color=D.MUTED, zorder=5,
                    clip_on=False)
            continue
        R, B = tables[method]
        mean, se = R.mean(0), R.std(0, ddof=1) / np.sqrt(len(R))
        ax.bar(pos + off, mean, width, yerr=se, color=D.METHOD_COLORS[method], edgecolor="white", linewidth=0.3,
               hatch=D.METHOD_HATCHES[method], zorder=2,
               error_kw={"elinewidth": 0.5, "capsize": 0.8, "capthick": 0.5, "ecolor": D.MUTED})
        if method == "ours":
            for p, g in zip(pos + off, B.mean(0)):
                ax.plot([p - 0.7 * width, p + 0.7 * width], [g, g], color=D.INK, lw=1.3, solid_capstyle="butt",
                        zorder=4, path_effects=[patheffects.withStroke(linewidth=2.2, foreground="white")])
    ax.axhline(0, color=D.INK, lw=0.6, zorder=1)
    ax.grid(axis="y", color=D.GRID, lw=0.4, zorder=0)
    ax.tick_params(axis="x", length=0, pad=4)  # clear of the "not run" crosses at zero
    labels = [task_label(t) for t in names] + ["Mean"]
    if negative:  # bars hang from zero: task labels on top
        lowest = min(all_values + [float((R.mean(0) - R.std(0, ddof=1) / np.sqrt(len(R))).min())
                                   for R, _ in tables.values()])
        ax.set_ylim(math.floor(lowest / 10) * 10, 0)
        ax.spines["bottom"].set_visible(False)
        ax.xaxis.set_ticks_position("top")
    else:
        ax.set_ylim(0, math.ceil(max(all_values) * 10 + 0.5) / 10)
    ax.set_xticks(pos, labels)
    ax.set_ylabel(rf"Discounted return ($\gamma = {D.GAMMA[seq]:g}$)", labelpad=2)
    name, learner = D.SEQUENCE_LABELS[seq]
    # the same pad for every panel, so titles in a row line up whether the task labels sit above or below
    ax.set_title(f"{f'({letter}) ' if letter else ''}{name} ({learner})", pad=14)
    return any(m not in tables for m in D.METHODS)


def legend(fig, ncol: int, placeholder: bool, floor: bool = False) -> None:
    handles = [Patch(facecolor=D.METHOD_COLORS[m], edgecolor="white", linewidth=0.3, hatch=D.METHOD_HATCHES[m],
                     label=D.METHOD_LABELS[m]) for m in D.METHODS]
    handles.insert(1, Line2D([], [], color=D.INK, lw=1.3, label="Certified lower bound"))
    if placeholder:
        handles.append(Line2D([], [], ls="none", marker="x", ms=3.2, mew=0.7, color=D.MUTED, label="Not run"))
    if floor:
        handles.append(Line2D([], [], color=D.MUTED, lw=0.8, ls=(0, (1, 1.5)), label="Worst possible return"))
    fig.legend(handles=handles, loc="outside lower center", ncol=ncol, handlelength=1.6, columnspacing=1.0)


def draw_all(sequences: list[str], out: Path, bounds: str = "known") -> None:
    n = len(sequences)
    ncols = 2 if n > 1 else 1
    nrows = math.ceil(n / ncols)
    fig, axes = plt.subplots(nrows, ncols, figsize=(D.TEXT_WIDTH, 0.5 + 1.65 * nrows), layout="constrained",
                             squeeze=False)
    fig.get_layout_engine().set(w_pad=0.03, h_pad=0.03, wspace=0.05, hspace=0.06)
    floor = bounds == "confidence"
    missing = [panel(ax, seq, D.load_rows(seq, out, bounds), letter="abcdefgh"[k], floor=floor)
               for k, (ax, seq) in enumerate(zip(axes.flat, sequences))]
    for ax in list(axes.flat)[n:]:
        ax.set_visible(False)
    legend(fig, ncol=5, placeholder=any(missing), floor=floor and any(D.WORST_RETURN[s] < 0 for s in sequences))
    save(fig, out / f"final_performance_all{suffix(bounds)}")


def draw_one(seq: str, out: Path, bounds: str = "known") -> None:
    fig, ax = plt.subplots(figsize=(D.COLUMN_WIDTH, 2.5), layout="constrained")
    fig.get_layout_engine().set(w_pad=0.03, h_pad=0.03)
    floor = bounds == "confidence" and D.WORST_RETURN[seq] < 0
    legend(fig, ncol=3, placeholder=panel(ax, seq, D.load_rows(seq, out, bounds), floor=floor), floor=floor)
    save(fig, out / f"final_performance_{seq}{suffix(bounds)}")


def suffix(bounds: str) -> str:
    return "" if bounds == "known" else f"_{bounds}"


def save(fig, path: Path) -> None:
    for ext in ("pdf", "png"):
        fig.savefig(path.with_suffix(f".{ext}"))
    plt.close(fig)
    print(f"wrote {path}.pdf and .png")


def report(sequences: list[str], out: Path, bounds: str = "known") -> None:
    for seq in sequences:
        names, tables = final_tables(D.load_rows(seq, out, bounds))
        print(f"\n{seq}: final greedy return per task (mean over seeds)", "  ".join(names), "mean")
        for method, (R, B) in tables.items():
            line = "  ".join(f"{v:8.3f}" for v in R.mean(0))
            bound = "" if np.isnan(B).all() else " | bound " + "  ".join(f"{v:8.3f}" for v in B.mean(0))
            print(f"  {D.METHOD_LABELS[method]:28s} {line}{bound}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--sequences", nargs="+", choices=tuple(D.RUNS), default=list(D.RUNS))
    parser.add_argument("--out", type=Path, default=D.OUT)
    parser.add_argument("--bounds", choices=D.BOUND_SOURCES, default="known",
                        help="Our bounds on the exact models (known) or under confidence sets of 1M transitions.")
    args = parser.parse_args()
    draw_all(args.sequences, args.out, args.bounds)
    for seq in args.sequences:
        draw_one(seq, args.out, args.bounds)
    report(args.sequences, args.out, args.bounds)


if __name__ == "__main__":
    main()
