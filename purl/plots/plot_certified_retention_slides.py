"""Extra figures for the slide deck, read from the trajectory_retention/frozenlake run artefacts."""
import json
import sys
from pathlib import Path

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from purl import paths

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

RUNS = paths.FROZENLAKE / "runs"
SEQ = RUNS / "budget_500k/slippery_5x5_sequence"
SCALING = RUNS / "slippery_reverse_8x8/task1_models/confidence_data_scaling_seed_3.json"
OUT = paths.FROZENLAKE / "certified_retention_20261105/figures"

BLUE, ORANGE, INK = "#2a7bd5", "#ec6b3a", "#222222"
plt.rcParams.update({
    "font.family": "STIXGeneral", "mathtext.fontset": "stix", "font.size": 9,
    "axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": INK,
})


def heatmaps():
    fig, axes = plt.subplots(1, 2, figsize=(4.6, 2.15), constrained_layout=True)
    for ax, name, title in zip(axes, ["certified", "unconstrained"], ["Certified (ours)", "Unconstrained PPO"]):
        df = pd.read_csv(SEQ / f"returns_{name}.csv")
        mean = df.groupby(["task_i", "after_task_j"])["return"].mean().unstack()
        grid = np.full((5, 5), np.nan)
        for i in range(1, 6):
            for j in range(i, 6):
                grid[i - 1, j - 1] = mean.loc[i, j]
        im = ax.imshow(grid, cmap="Blues", vmin=0, vmax=0.65)
        for i in range(5):
            for j in range(i, 5):
                v = grid[i, j]
                ax.text(j, i, f"{v:.2f}", ha="center", va="center", fontsize=7.5,
                        color="white" if v > 0.4 else INK)
        ax.set_xticks(range(5), [str(k) for k in range(1, 6)])
        ax.set_yticks(range(5), [str(k) for k in range(1, 6)])
        ax.set_xlabel("after training task $j$")
        ax.set_title(title, fontsize=10)
        for s in ax.spines.values():
            s.set_visible(False)
        ax.tick_params(length=0)
    axes[0].set_ylabel("return on task $i$")
    cb = fig.colorbar(im, ax=axes, shrink=0.85, pad=0.02)
    cb.outline.set_visible(False)
    cb.set_label(r"discounted return ($\gamma=0.98$)")
    fig.savefig(OUT / "continual_5task_heatmaps.pdf")
    plt.close(fig)


def bounds():
    df = pd.read_csv(SEQ / "guaranteed_bounds.csv")
    fig, ax = plt.subplots(figsize=(2.25, 2.15), constrained_layout=True)
    x = df["task"].to_numpy()
    ax.bar(x, df["min_return_later_mean"], width=0.62, color=BLUE, label="worst return later")
    ax.hlines(df["guaranteed_mean"], x - 0.31, x + 0.31, color=INK, lw=2.2, label="guaranteed bound")
    ax.set_xticks(x)
    ax.set_xlabel("task $i$")
    ax.set_ylabel("discounted return")
    ax.set_ylim(0, 0.75)
    ax.grid(axis="y", color="#dddddd", lw=0.6)
    ax.set_axisbelow(True)
    ax.legend(frameon=False, fontsize=7.5, loc="upper right")
    fig.savefig(OUT / "continual_5task_bounds.pdf")
    plt.close(fig)


def data_scaling():
    d = json.loads(SCALING.read_text())
    n = [d["training_log"]["transitions"]] + [f["transitions"] for f in d["fresh"]]
    lb = [d["training_log"]["greedy_lower_bound"]] + [f["greedy_lower_bound"] for f in d["fresh"]]
    true = d["true_return"]["greedy"]
    fig, ax = plt.subplots(figsize=(2.7, 2.2), constrained_layout=True)
    ax.axhline(true, color=ORANGE, ls="--", lw=1.4, label=f"true return ({true:.2f})")
    ax.plot(n, lb, "o-", color=BLUE, lw=1.6, ms=4.5, label="certified lower bound")
    ax.annotate("PPO training log", (n[0], lb[0]), xytext=(8, -2), textcoords="offset points", fontsize=7.5)
    ax.set_xscale("log")
    ax.set_xlabel("source-task transitions")
    ax.set_ylabel(r"discounted return ($\gamma=0.99$)")
    ax.set_ylim(0, 0.6)
    ax.grid(axis="y", color="#dddddd", lw=0.6)
    ax.legend(frameon=False, fontsize=7.5, loc="center right")
    fig.savefig(OUT / "confidence_data_scaling.pdf")
    plt.close(fig)


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    heatmaps()
    bounds()
    data_scaling()
