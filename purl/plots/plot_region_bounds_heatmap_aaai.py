#!/usr/bin/env python3
"""AAAI column heatmap: certified bounds of the task-specific parameter regions after adapting to every task, for the
certified runs without the true MDP (FrozenLake 5x5, Acrobot, MountainCar, CartPole), each under its own confidence sets.
Every set respects the continual protocol: task i's data were collected in task i by the actor saved after task i, never
by a later actor. FrozenLake: the run's (certified_sharedcritic) region certificates from its PPO training transitions
(joint >= 0.95; a task the run left uncertified counts as the trivial bound 0, as in certified_guarantees_bars).
Control suites: confidence_control_runs_20261216/tighten_20261218/compliant_bounds.py (time-uniform count bound,
joint >= 0.97): Acrobot from the run's own 1B transitions at temperature 64; MountainCar and CartPole from 12B at
temperature 0.1 (three independent 4B collections, pooled). The arm F version of 2026-12-18 (half of its T1 and T2
data were final-actor rollouts) is kept in continual_figures_20261110/superseded_armF_20261218/.

    python plot_region_bounds_heatmap_aaai.py

Row i: the parameter region certified for task i; column k: after adapting to task k. Cell: the certified lower bound,
on task i, of the region in force after task k (C_k, the intersection of the boxes certified for tasks 1..k). The
control runs certify no box after their last task (nothing is trained after it), so that box was certified post hoc
exactly as the runs certify every earlier task (tighten_20261218/certify_last_task.py: the final actor, task K's own
1B tau-64 data, rho 0.9, inside C_{K-1}); FrozenLake's run certifies a box after every task. Columns before task i: not applicable. Layout: FrozenLake
and Acrobot on top, MountainCar and CartPole below, panel widths proportional to their columns so the cells match. Scaled returns (anchors.json: 0 = worst, 1 = optimum), mean over 10 seeds. Blue ramp and cell style of the
FrozenLake AAAI heatmaps (continual_all_methods_aaai.py). 3.3125 in wide (AAAI \\columnwidth), STIX, TrueType fonts.
Writes region_bounds_heatmap.{pdf,png,csv} to continual_figures_20261110/.
"""
import csv
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.cm import ScalarMappable  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap, Normalize, to_rgb  # noqa: E402
from matplotlib.patches import Rectangle  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from purl.plots import continual_figure_data as D  # noqa: E402


BOUNDS = D.ARTIFACTS / "confidence_control_runs_20261216/tighten_20261218/compliant"
SUITES = [("frozenlake", "FrozenLake 5×5"), ("acrobot", "Acrobot"), ("mountaincar", "MountainCar"),
          ("cartpole", "CartPole")]
FL_RUN = D.FROZENLAKE / "certified_sharedcritic"
BLUES = ["#cde2fb", "#b7d3f6", "#9ec5f4", "#86b6ef", "#6da7ec", "#5598e7", "#3987e5", "#2a78d6", "#256abf",
         "#1c5cab", "#184f95", "#104281", "#0d366b"]
CMAP = LinearSegmentedColormap.from_list("blue_100_700", BLUES)
GAP = 0.08  # white gap between cells, in cell units


def luminance(rgb) -> float:
    lin = [c / 12.92 if c <= 0.04045 else ((c + 0.055) / 1.055) ** 2.4 for c in rgb]
    return 0.2126 * lin[0] + 0.7152 * lin[1] + 0.0722 * lin[2]


def matrix(suite: str) -> np.ndarray:
    """[region of task i, after adapting to task k] mean scaled bound; NaN where not applicable."""
    if suite == "frozenlake":
        return matrix_frozenlake()
    b, u = np.array(D.control_anchors()[suite]["baseline"]), np.array(D.control_anchors()[suite]["optimum"])
    K = len(b)
    rows = [r for p in sorted(BOUNDS.glob(f"{suite}_seed*.csv")) for r in csv.DictReader(p.open())]
    assert all(r["holds"] == "True" for r in rows), suite
    M = np.full((K, K), np.nan)
    for i in range(K):
        for k in range(i, K):
            vals = [(float(r["bound"]) - b[i]) / (u[i] - b[i]) for r in rows
                    if r["kind"] == f"region_after_T{k + 1}" and int(r["task_index"]) == i]
            assert len(vals) == 10, (suite, i, k, len(vals))
            M[i, k] = np.mean(vals)
    return M


def matrix_frozenlake() -> np.ndarray:
    """The run's region certificates (confidence_set_value) at every stage, scaled by the optimum (b = 0)."""
    from purl.certified_crl.metrics import loaders

    u = np.array(next(iter({tuple(r.metadata["optimal_returns"])
                            for r in loaders.load_frozenlake_runs(D.FROZENLAKE / "crl_finetune")})))
    K = len(u)
    seeds = []
    for s in range(10):
        result = json.loads((FL_RUN / f"seed_{s}" / "result.json").read_text())
        M = np.full((K, K), np.nan)
        for k, task in enumerate(result["tasks"]):
            for c in task.get("region_certificates") or []:
                M[c["task"] - 1, k] = c["confidence_set_value"] / u[c["task"] - 1]
        upper = np.triu(np.ones((K, K), bool))
        M[upper & np.isnan(M)] = 0.0  # a task the run left uncertified: the trivial bound
        seeds.append(np.maximum(M, 0.0))
    return np.mean(seeds, axis=0)


def draw(ax, title: str, M: np.ndarray, table: list, suite: str) -> None:
    n_rows, n_cols = M.shape
    for i in range(n_rows):
        for k in range(n_cols):
            if np.isnan(M[i, k]):
                ax.add_patch(Rectangle((k - 0.5 + GAP / 2, i - 0.5 + GAP / 2), 1 - GAP, 1 - GAP,
                                       facecolor=D.PLACEHOLDER, edgecolor="none"))
                ax.text(k, i, "–", ha="center", va="center", fontsize=D.MIN_FONT, color=D.MUTED)
                continue
            fill = CMAP(float(np.clip(M[i, k], 0, 1)))
            ax.add_patch(Rectangle((k - 0.5 + GAP / 2, i - 0.5 + GAP / 2), 1 - GAP, 1 - GAP, facecolor=fill,
                                   edgecolor="none"))
            ax.text(k, i, f"{M[i, k]:.2f}", ha="center", va="center", fontsize=D.MIN_FONT,
                    color="white" if luminance(to_rgb(fill)) < 0.3 else D.INK)
            table.append({"sequence": suite, "region_of_task": i + 1, "after_adapting_to": k + 1,
                          "certified_bound": round(float(M[i, k]), 4)})
    ax.set_xlim(-0.5, n_cols - 0.5)
    ax.set_ylim(n_rows - 0.5, -0.5)
    ax.set_aspect("equal")
    ax.set_xticks(range(n_cols), [f"$T_{k + 1}$" for k in range(n_cols)])
    ax.set_yticks(range(n_rows), [f"$T_{i + 1}$" for i in range(n_rows)])
    ax.tick_params(length=0, labelsize=6.5, pad=1)
    for side in ("left", "bottom", "top", "right"):
        ax.spines[side].set_visible(False)
    ax.set_title(title, fontsize=7.5, pad=2)


def main() -> None:
    plt.rcParams.update(D.RC_PARAMS)
    mats = {suite: matrix(suite) for suite, _ in SUITES}
    titles = dict(SUITES)
    fig = plt.figure(figsize=(D.COLUMN_WIDTH, 3.0), layout="constrained")
    fig.get_layout_engine().set(w_pad=0.02, h_pad=0.02, wspace=0.03, hspace=0.03)
    rows = fig.add_gridspec(2, 1, height_ratios=[5.6, 3.6])
    top = rows[0].subgridspec(1, 2, width_ratios=[5, 3])
    bottom = rows[1].subgridspec(1, 3, width_ratios=[3, 3, 2])
    table = []
    for cell, suite in ((top[0, 0], "frozenlake"), (top[0, 1], "acrobot"), (bottom[0, 0], "mountaincar"),
                        (bottom[0, 1], "cartpole")):
        ax = fig.add_subplot(cell)
        draw(ax, titles[suite], mats[suite], table, suite)
        if suite == "acrobot":
            ax.set_anchor("N")  # top-aligned with FrozenLake
    cax = fig.add_subplot(bottom[0, 2].subgridspec(1, 3, width_ratios=[0.5, 0.18, 1.3])[0, 1])
    bar = fig.colorbar(ScalarMappable(norm=Normalize(0, 1), cmap=CMAP), cax=cax)
    bar.set_ticks([0, 0.5, 1], labels=["0", "0.5", "1"])
    bar.ax.tick_params(labelsize=6, length=2, width=0.5, pad=1)
    bar.outline.set_visible(False)
    bar.set_label("Certified bound", fontsize=6.5, labelpad=2)
    fig.supxlabel("After adapting to", fontsize=7)
    fig.supylabel("Region of task", fontsize=7)
    out = D.OUT / "region_bounds_heatmap"
    fig.savefig(out.with_suffix(".pdf"))
    fig.savefig(out.with_suffix(".png"))
    with out.with_suffix(".csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(table[0]))
        writer.writeheader()
        writer.writerows(table)
    print("Saved", out.with_suffix(".pdf"))


if __name__ == "__main__":
    main()
