#!/usr/bin/env python3
"""AAAI-style heatmaps of a finite-MDP continual sequence: discounted return on task i after training through task j.

    python plot_discrete_continual_heatmaps.py --suite cartpole [--gamma 0.99]

One 3 x 3 panel per method (certified retention, plain SAC, LwF lambda 1 / 100, CLEAR), in one row. Cell (i, j) is the
exact expected discounted return (gamma 0.99, SAC's training discount, 200-step horizon) on task i of the greedy
policy saved after training on task j (``model_after_<task j>.pt``), mean over 10 seeds; cells with j < i (task not
yet seen) are blank. Forgetting shows as a column of a row fading to the right.

Style as ``continual_heatmaps_aaai.py`` (5x5 FrozenLake): STIX fonts, TrueType, no figure title, a white gap between
cells, values printed in every cell. Double-column width (7 in). One sequential blue ramp (dataviz reference palette,
steps 100-700) on a shared scale across the panels; darker is better (a higher, i.e. less negative, return).
Writes stage_returns.csv (every method, seed, stage and task) and the figure to
artifacts/discrete_continual_sac/heatmaps_<suite>_20261109/.
"""

from __future__ import annotations

import argparse
import csv
import math
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402
from matplotlib.cm import ScalarMappable  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap, Normalize, to_rgb  # noqa: E402
from matplotlib.patches import Rectangle  # noqa: E402

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
from purl import paths  # noqa: E402

from purl.experiments import mountaincar_certified_retention as M  # noqa: E402
from purl.experiments import run_discrete_continual_rl as runner  # noqa: E402

RUNS = paths.CONTROL / "discrete_continual_sac"
RUN_SUFFIX = {"cartpole": "te0.5_1m_20261108", "acrobot": "te0.5_amax20_1m_20261108"}
# (panel label, run prefix), in the bar chart's order
METHODS = [
    ("Certified retention (ours)", "certified0.9"),
    ("SAC", "plain"),
    (r"LwF ($\lambda = 1$)", "lwf1"),
    (r"LwF ($\lambda = 100$)", "lwf100"),
    ("CLEAR", "clear"),
]
INK = "#0b0b0b"
BLUES = ["#cde2fb", "#b7d3f6", "#9ec5f4", "#86b6ef", "#6da7ec", "#5598e7", "#3987e5", "#2a78d6", "#256abf",
         "#1c5cab", "#184f95", "#104281", "#0d366b"]
CMAP = LinearSegmentedColormap.from_list("blue_100_700", BLUES)
GAP = 0.08
plt.rcParams.update({
    "font.family": "STIXGeneral", "mathtext.fontset": "stix", "font.size": 8, "axes.labelsize": 8,
    "axes.titlesize": 8, "xtick.labelsize": 7, "ytick.labelsize": 7, "pdf.fonttype": 42, "ps.fonttype": 42,
    "savefig.dpi": 600, "axes.linewidth": 0.6,
})


def compute(suite_name: str, gamma: float, out: Path) -> list[dict]:
    torch.set_num_threads(1)
    suite = runner.load_suite(suite_name)
    feats = runner.feature_table(suite, "onehot")
    S, names = suite.n_states, [t.name for t in suite.tasks]
    models = [M.ExactTaskModel.from_task_model(suite.model(k)) for k in range(len(names))]
    xs = [torch.tensor(feats[k * S:(k + 1) * S]).double()[m.live] for k, m in enumerate(models)]

    def exact(m, probs_live):
        probs = torch.zeros(m.n_states, m.n_actions, dtype=torch.float64)
        probs[m.live] = probs_live
        V = torch.zeros(m.n_states, dtype=torch.float64)
        for _ in range(m.horizon):
            Q = m.reward + gamma * (m.P @ V).reshape(m.n_states, m.n_actions)
            V = torch.where(m.terminal, 0.0, (probs * Q).sum(-1))
        return float(m.mu @ V)

    rows = []
    for label, prefix in METHODS:
        run = RUNS / f"{suite_name}_{prefix}_{RUN_SUFFIX[suite_name]}"
        for seed in range(10):
            for j, stage in enumerate(names):
                state = torch.load(run / f"seed_{seed}" / f"model_after_{stage}.pt")
                actor = torch.nn.Sequential(torch.nn.Linear(feats.shape[1], 64), torch.nn.ReLU(),
                                            torch.nn.Linear(64, 64), torch.nn.ReLU(),
                                            torch.nn.Linear(64, suite.n_actions))
                actor.load_state_dict(state["actor"])
                if any(torch.isnan(p).any() for p in actor.parameters()):
                    raise RuntimeError(f"{run.name} seed {seed} after {stage}: NaN actor")
                for i, (task, m, x) in enumerate(zip(names, models, xs)):
                    with torch.no_grad():
                        greedy = torch.nn.functional.one_hot(actor(x.float()).argmax(1), suite.n_actions).double()
                    rows.append({"method": label, "seed": seed, "after_task": stage, "task": task,
                                 "discounted_return": exact(m, greedy)})
    out.mkdir(parents=True, exist_ok=True)
    with (out / "stage_returns.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    return rows


def luminance(rgb) -> float:
    lin = [c / 12.92 if c <= 0.04045 else ((c + 0.055) / 1.055) ** 2.4 for c in rgb]
    return 0.2126 * lin[0] + 0.7152 * lin[1] + 0.0722 * lin[2]


def plot(rows: list[dict], suite_name: str, gamma: float, out: Path) -> None:
    names = list(dict.fromkeys(r["task"] for r in rows))
    K = len(names)
    data = {}
    for label, _ in METHODS:
        R = np.full((K, K), np.nan)
        for i, task in enumerate(names):
            for j, stage in enumerate(names):
                if j >= i:
                    R[i, j] = np.mean([r["discounted_return"] for r in rows
                                       if r["method"] == label and r["task"] == task and r["after_task"] == stage])
        data[label] = R
    values = np.concatenate([R[~np.isnan(R)] for R in data.values()])
    vmin, vmax = math.floor(values.min() / 10) * 10, math.ceil(values.max() / 10) * 10
    norm = Normalize(vmin, vmax)
    # The height makes the cells about square (no set_aspect: constrained layout misplaces labels of fixed-aspect axes).
    fig, axes = plt.subplots(1, len(METHODS), figsize=(7.0, 1.72), layout="constrained", sharey=True)
    fig.get_layout_engine().set(w_pad=0.04, h_pad=0.04, wspace=0.04)
    labels = [n.replace("_", "\n") for n in names]
    for ax, (label, _) in zip(axes, METHODS):
        R = data[label]
        for i in range(K):
            for j in range(i, K):
                fill = CMAP(norm(R[i, j]))
                ax.add_patch(Rectangle((j - 0.5 + GAP / 2, i - 0.5 + GAP / 2), 1 - GAP, 1 - GAP, facecolor=fill,
                                       edgecolor="none"))
                ax.text(j, i, f"{R[i, j]:.1f}".replace("-", "\u2212"), ha="center", va="center", fontsize=6.5,
                        color="white" if luminance(to_rgb(fill)) < 0.3 else INK)
        ax.set_xlim(-0.5, K - 0.5)
        ax.set_ylim(K - 0.5, -0.5)
        ax.set_xticks(range(K), labels, linespacing=0.9)
        ax.set_yticks(range(K), labels)
        ax.tick_params(length=0, pad=1.5)
        for spine in ax.spines.values():
            spine.set_visible(False)
        ax.set_title(label, pad=3)
    axes[0].set_yticks(range(K), [n.replace("_", " ") for n in names])
    axes[0].set_ylabel("Evaluated on", labelpad=1)
    fig.supxlabel("After training on", fontsize=8)
    cbar = fig.colorbar(ScalarMappable(norm=norm, cmap=CMAP), ax=axes, orientation="vertical", fraction=0.03,
                        pad=0.01, aspect=25)
    cbar.set_label(rf"Discounted return ($\gamma = {gamma:g}$)", labelpad=2)
    cbar.ax.tick_params(labelsize=7, length=2, width=0.6)
    cbar.outline.set_visible(False)
    for ext in ("pdf", "png"):
        fig.savefig(out / f"returns_heatmap_{suite_name}.{ext}")
    plt.close(fig)
    print(f"wrote {out}/returns_heatmap_{suite_name}.pdf and .png (scale {vmin} to {vmax})")
    for label, R in data.items():
        print(label)
        for i, task in enumerate(names):
            print(f"  {task:12s}", "  ".join("   --  " if np.isnan(v) else f"{v:7.1f}" for v in R[i]))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--suite", choices=tuple(RUN_SUFFIX), default="cartpole")
    parser.add_argument("--gamma", type=float, default=0.99)
    args = parser.parse_args()
    out = RUNS / f"heatmaps_{args.suite}_20261109"
    rows = compute(args.suite, args.gamma, out)
    plot(rows, args.suite, args.gamma, out)


if __name__ == "__main__":
    main()
