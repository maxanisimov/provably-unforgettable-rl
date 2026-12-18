#!/usr/bin/env python3
"""AAAI-style forgetting figure: the return on each earlier task after training on every later task, per method.

    python plot_continual_forgetting.py [--sequences frozenlake mountaincar cartpole acrobot]

Grid of panels: one row per sequence, one column per method (certified retention, fine-tuning, EWC, LwF, CLEAR, GEM,
A-GEM). In a panel, the line of task i starts when task i has been trained and follows its exact expected discounted
return of the greedy policy after training on each later task, mean over 10 seeds; a falling line is forgetting.
Tasks are told apart by an ordinal grey ramp and by marker. The dashed lines in our panels are the certified lower
bounds of the earlier tasks (constant over the later stages; see continual_figure_data.py). A method without runs on
a sequence is a grey "not run" panel. The last task of each sequence has no later stage and is not drawn.

AAAI format: saved at the full text width (7.0 in, a figure* environment) with no scaling needed, so the printed
fonts are 8 pt (labels), 7 pt (ticks, legend), STIX (Times) embedded as TrueType. Reads stage_returns_<sequence>.csv
(continual_figure_data.py) and writes forgetting_<all|sequence>.{pdf,png} next to it: the combined grid (7.0 x 4.0
in) and one single-row figure per sequence (7.0 x 1.5 in).

--bounds confidence (output suffix _confidence) draws our bounds under unknown dynamics everywhere (confidence sets
from 1M transitions per task; continual_figure_data.load_rows), with a dotted line at the worst possible return of
each known-model sequence, where a bound carries no information.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.patches import Rectangle  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from purl.plots import continual_figure_data as D  # noqa: E402

plt.rcParams.update(D.RC_PARAMS)
TASK_SHADES = ["#0b0b0b", "#52514e", "#85847f", "#b0afa9"]  # ordinal: task 1 darkest
TASK_MARKERS = ["o", "s", "^", "D"]
COLUMN_TITLES = {**D.METHOD_LABELS, "ours": "Ours (certified)"}


def series(rows: list[dict], method: str) -> tuple[list[str], dict[int, np.ndarray], dict[int, float]]:
    """Task names, mean return of each earlier task i over stages i..K-1, and its mean certified bound."""
    names = list(dict.fromkeys(t for _, t in sorted({(r["task_index"], r["task"]) for r in rows})))
    K = len(names)
    mine = [r for r in rows if r["method"] == method]
    means, bounds = {}, {}
    for i in range(K - 1):
        means[i] = np.array([np.mean([r["return"] for r in mine if r["task_index"] == i and r["stage"] == j])
                             for j in range(i, K)])
        b = [r["bound"] for r in mine if r["task_index"] == i]
        bounds[i] = float(np.mean(b)) if b and not np.isnan(b).any() else float("nan")
    return names, means, bounds


def draw(sequences: list[str], path: Path, bounds: str = "known") -> None:
    data = {s: D.load_rows(s, path.parent, bounds) for s in sequences}
    floor = bounds == "confidence" and any(D.WORST_RETURN[s] < 0 for s in sequences)
    n_rows, n_cols = len(sequences), len(D.METHODS)
    height = 0.62 + 0.85 * n_rows
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(D.TEXT_WIDTH, height), layout="constrained", squeeze=False,
                             sharex="row", sharey="row")
    fig.get_layout_engine().set(w_pad=0.015, h_pad=0.02, wspace=0.025, hspace=0.05)
    max_tasks = 0
    for row, seq in enumerate(sequences):
        rows = data[seq]
        names = list(dict.fromkeys(t for _, t in sorted({(r["task_index"], r["task"]) for r in rows})))
        K = len(names)
        max_tasks = max(max_tasks, K - 1)
        present = {r["method"] for r in rows}
        values = [r["return"] for r in rows if r["task_index"] < K - 1] + \
                 [r["bound"] for r in rows if r["task_index"] < K - 1 and r["bound"] == r["bound"]]
        if floor and D.WORST_RETURN[seq] < 0:
            values.append(D.WORST_RETURN[seq])
        lo, hi = min(values), max(values)
        pad = 0.06 * (hi - lo)
        for col, method in enumerate(D.METHODS):
            ax = axes[row, col]
            ax.set_xlim(-0.35, K - 1 + 0.35)
            ax.set_ylim(lo - pad, hi + pad)
            ax.set_xticks(range(K), [str(k + 1) for k in range(K)])
            ax.grid(axis="y", color=D.GRID, lw=0.4, zorder=0)
            if floor and D.WORST_RETURN[seq] < 0:
                ax.axhline(D.WORST_RETURN[seq], color=D.MUTED, lw=0.8, ls=(0, (1, 1.5)), zorder=1)
            if row == 0:
                ax.set_title(COLUMN_TITLES[method], pad=4)
            # identity band in the method's colour (the colour it has in the final-performance figure)
            ax.add_patch(Rectangle((0, 1.0), 1, 0.035, transform=ax.transAxes, facecolor=D.METHOD_COLORS[method],
                                   edgecolor="none", clip_on=False, zorder=3))
            if method not in present:
                ax.set_facecolor(D.PLACEHOLDER)
                ax.text(0.5, 0.5, "not run", transform=ax.transAxes, ha="center", va="center", color=D.MUTED,
                        fontsize=7, style="italic")
                continue
            _, means, bounds = series(rows, method)
            for i, m in means.items():
                x = np.arange(i, K)
                if bounds[i] == bounds[i]:
                    ax.plot([i, K - 1], [bounds[i]] * 2, color=TASK_SHADES[i], lw=0.9, ls=(0, (3, 1.6)), zorder=2)
                ax.plot(x, m, color=TASK_SHADES[i], lw=1.1, marker=TASK_MARKERS[i], ms=3.0, mew=0.5,
                        mfc=TASK_SHADES[i], mec="white", zorder=4)
        name, learner = D.SEQUENCE_LABELS[seq]
        axes[row, 0].set_ylabel(f"{name} ({learner})\nreturn, $\\gamma = {D.GAMMA[seq]:g}$", fontsize=7,
                                labelpad=2)
    fig.supxlabel("After training on task", fontsize=8)
    handles = [Line2D([], [], color=TASK_SHADES[i], lw=1.1, marker=TASK_MARKERS[i], ms=3.0, mec="white", mew=0.5,
                      label=f"Task {i + 1}") for i in range(max_tasks)]
    handles.append(Line2D([], [], color=D.MUTED, lw=0.9, ls=(0, (3, 1.6)), label="Certified lower bound (ours)"))
    if floor:
        handles.append(Line2D([], [], color=D.MUTED, lw=0.8, ls=(0, (1, 1.5)), label="Worst possible return"))
    fig.legend(handles=handles, loc="outside upper center", ncol=len(handles), handlelength=2.0, columnspacing=1.2)
    for ext in ("pdf", "png"):
        fig.savefig(path.with_suffix(f".{ext}"))
    plt.close(fig)
    print(f"wrote {path}.pdf and .png")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--sequences", nargs="+", choices=tuple(D.RUNS), default=list(D.RUNS))
    parser.add_argument("--out", type=Path, default=D.OUT)
    parser.add_argument("--bounds", choices=D.BOUND_SOURCES, default="known",
                        help="Our bounds on the exact models (known) or under confidence sets of 1M transitions.")
    args = parser.parse_args()
    tag = "" if args.bounds == "known" else f"_{args.bounds}"
    draw(args.sequences, args.out / f"forgetting_all{tag}", args.bounds)
    for seq in args.sequences:
        draw([seq], args.out / f"forgetting_{seq}{tag}", args.bounds)


if __name__ == "__main__":
    main()
