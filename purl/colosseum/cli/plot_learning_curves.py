"""Learning curves of every method on a Colosseum sequence: one panel per task plus the average over all tasks.

    python -m purl.colosseum.cli.plot_learning_curves --sequence taxi_sequence

Each run logs the exact expected return of the deployed policy on every task every 10 PPO rollouts (``curves`` in
result.json; for PNN the column it would use for that task). The x-axis is the environment step over the whole
sequence (1M per task), the y-axis the return divided by the task's optimal return; lines are means over seeds with a
±1 s.e. band. Each task panel shades the task's own training window. For PURL the black dashed segment is the mean
certified lower bound of that task, drawn from the stage where it is certified. The grey dotted line is the
uniform-random policy. Colours follow the standing continual-learning palette (PNN violet: unused in this figure);
line styles separate the methods without colour. Writes <runs>/<sequence>/learning_curves_<policy>.{png,pdf}.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

from purl import paths

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

RUNS = [  # label, run folder, colour, line style; draw order = legend order
    ("PURL (certified)", "crl_certified", "#2a78d6", "-"),
    ("Fine-tuning (PPO)", "crl_finetune", "#eb6834", (0, (5, 2))),
    ("LwF", "crl_lwf", "#eda100", (0, (1, 1.5))),
    ("CLEAR", "crl_clear", "#e87ba4", (0, (6, 1.5, 1, 1.5))),
    ("PNN", "crl_pnn", "#4a3aa7", (0, (2.5, 1.5, 2.5, 1.5, 0.8, 1.5))),
]
INK, MUTED, GRID = "#1f1f1f", "#6b6b6b", "#e6e6e6"


def run_curves(result: dict, policy: str) -> tuple[np.ndarray, np.ndarray]:
    """x [N] (steps over the sequence) and Y [N, K] returns, with the initial and every stage-end evaluation."""
    K = len(result["optimal_returns"])
    budget = [int(t["interactions"]) for t in result["tasks"]]
    offsets = np.concatenate([[0], np.cumsum(budget)])
    c = result["curves"]
    xs = [0.0] + [float(offsets[j - 1] + s) for j, s in zip(c["task"], c["step"])]
    ys = [result[f"initial_returns_{policy}"]] + list(c[policy])
    R = np.array(result[f"returns_{policy}"])  # [task, stage]
    for j in range(K):
        xs.append(float(offsets[j + 1]))
        ys.append(list(R[:, j]))
    order = np.argsort(np.array(xs), kind="stable")
    x, Y = np.array(xs)[order], np.array(ys, dtype=float)[order]
    keep = np.r_[np.diff(x) > 0, True]  # one point per x (the stage-end evaluation wins)
    return x[keep], Y[keep]


def load(root: Path, run: str, policy: str):
    results = [json.loads(p.read_text()) for p in sorted((root / run).glob("seed_*/result.json"))]
    if not results:
        return None
    curves = [run_curves(r, policy) for r in results]
    x = curves[0][0]
    if any(len(c[0]) != len(x) or not np.allclose(c[0], x) for c in curves):
        raise RuntimeError(f"{run}: seeds logged different checkpoints.")
    Y = np.stack([c[1] for c in curves])  # [seed, N, K]
    guaranteed = None
    if results[0].get("mode") == "certified" and results[0].get("policy", "greedy") == policy:
        guaranteed = np.array([[g or 0.0 for g in r["guaranteed"]] for r in results])
    return {"x": x, "Y": Y, "guaranteed": guaranteed, "seeds": len(results), "first": results[0]}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--sequence", required=True)
    parser.add_argument("--policy", choices=["greedy", "sampled"], default="greedy")
    parser.add_argument("--root", type=Path, default=paths.COLOSSEUM / "runs")
    args = parser.parse_args()
    root = args.root / args.sequence
    data = {run: load(root, run, args.policy) for _, run, _, _ in RUNS}
    ref = next(d["first"] for d in data.values() if d is not None)
    opt = np.array(ref["optimal_returns"])
    rand = np.array(ref["random_policy_returns"]) / opt
    names = [t["name"] for t in ref["task_descriptions"]]
    K = len(opt)
    budget = [int(t["interactions"]) for t in ref["tasks"]]
    bounds = np.concatenate([[0], np.cumsum(budget)]) / 1e6

    plt.rcParams.update({"font.size": 8, "axes.edgecolor": MUTED, "axes.labelcolor": INK, "xtick.color": MUTED,
                         "ytick.color": MUTED, "axes.titlecolor": INK})
    fig, axes = plt.subplots(2, 3, figsize=(10.0, 5.4), sharex=True, sharey=True)
    panels = [(i, f"Task {i + 1}: {names[i]}") for i in range(K)] + [(None, f"Average over tasks 1-{K}")]
    for ax, (i, title) in zip(axes.flat, panels):
        for b in bounds[1:-1]:
            ax.axvline(b, color=GRID, lw=0.8, zorder=0)
        ax.grid(axis="y", color=GRID, lw=0.6, zorder=0)
        if i is not None:
            ax.axvspan(bounds[i], bounds[i + 1], color="#f1f1ef", zorder=0, lw=0)
            ax.axhline(rand[i], color=MUTED, lw=0.9, ls=(0, (1, 2)), zorder=1)
        else:
            ax.axhline(rand.mean(), color=MUTED, lw=0.9, ls=(0, (1, 2)), zorder=1)
        for label, run, color, style in RUNS:
            d = data[run]
            if d is None:
                continue
            x = d["x"] / 1e6
            Yn = d["Y"] / opt  # [seed, N, K]
            y = Yn[:, :, i] if i is not None else Yn.mean(-1)
            mean = y.mean(0)
            se = y.std(0, ddof=1) / np.sqrt(len(y)) if len(y) > 1 else np.zeros_like(mean)
            ax.fill_between(x, mean - se, mean + se, color=color, alpha=0.15, lw=0, zorder=2)
            ax.plot(x, mean, color=color, ls=style, lw=1.6, zorder=3)
            if d["guaranteed"] is not None and i is not None and d["guaranteed"][:, i].mean() > 0:
                g = d["guaranteed"][:, i].mean() / opt[i]
                ax.hlines(g, bounds[i + 1], bounds[-1], color=INK, lw=1.2, ls=(0, (3, 1.5)), zorder=4)
        ax.set_title(title, fontsize=9, loc="left")
        ax.set_xlim(0, bounds[-1])
        ax.set_ylim(-0.02, 1.05)
        ax.set_xticks(bounds)
        ax.tick_params(length=2)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
    for ax in axes[-1]:
        ax.set_xlabel("Environment steps over the sequence (millions)")
    for ax in axes[:, 0]:
        ax.set_ylabel(f"Return / optimum ({args.policy})")
    seeds = sorted({d["seeds"] for d in data.values() if d is not None})
    handles = [plt.Line2D([], [], color=c, ls=s, lw=1.6) for _, _, c, s in RUNS]
    labels = [lab for lab, _, _, _ in RUNS]
    handles += [plt.Line2D([], [], color=INK, lw=1.2, ls=(0, (3, 1.5))),
                plt.Line2D([], [], color=MUTED, lw=0.9, ls=(0, (1, 2))),
                matplotlib.patches.Patch(color="#f1f1ef")]
    labels += ["PURL certified lower bound", "Uniform-random policy", "Task's own training window"]
    fig.legend(handles, labels, loc="lower center", ncol=4, frameon=False, fontsize=8, bbox_to_anchor=(0.5, -0.01))
    fig.suptitle(f"{args.sequence}: learning curves (exact expected {ref['horizon']}-step return, mean ± 1 s.e. over "
                 f"{'/'.join(map(str, seeds))} seeds)", fontsize=10, x=0.01, ha="left", color=INK)
    fig.tight_layout(rect=(0, 0.09, 1, 0.98))
    out = root / f"learning_curves_{args.policy}"
    for ext in ("png", "pdf"):
        fig.savefig(f"{out}.{ext}", dpi=200, bbox_inches="tight")
    print(f"{out}.png")


if __name__ == "__main__":
    main()
