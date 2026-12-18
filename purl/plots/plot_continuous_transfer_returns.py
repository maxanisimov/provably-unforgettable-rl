"""Bar charts: return of each method's final policy in the finite MDP (exact) vs in the continuous-state environment
(Monte Carlo), per control suite, from continuous_transfer_eval's <suite>.csv. Mean ± s.e. over 10 seeds of the
average over the sequence's tasks (greedy policy, predicate goals). AAAI text width, STIX fonts."""
from __future__ import annotations

import argparse
import csv
from collections import defaultdict
import sys
from pathlib import Path

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from purl import paths

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

SUITES = [("mountaincar", "MountainCar"), ("cartpole", "CartPole"), ("acrobot_ppo", "Acrobot")]
PRETTY = {"SAC": "Fine-tuning (SAC)", "PPO": "Fine-tuning (PPO)", "LwF-0.1": "LwF (λ=0.1)", "LwF-1": "LwF (λ=1)",
          "LwF-10": "LwF (λ=10)", "LwF-100": "LwF (λ=100)", "CLEAR": "CLEAR", "GEM": "GEM", "A-GEM": "A-GEM",
          "EWC": "EWC", "SI": "SI", "MAS": "MAS", "PC": "PC", "PnC": "P&C", "Certified-0.9": "PURL (ρ=0.9)",
          "Certified-1.0": "PURL (ρ=1)"}
ORDER = ["Certified-0.9", "Certified-1.0", "LwF-0.1", "LwF-1", "LwF-10", "LwF-100", "CLEAR", "GEM", "A-GEM", "EWC", "SI",
         "MAS", "PC", "PnC", "SAC", "PPO"]
EXACT, CONT = "#9a9a9a", "#3b6fb6"


def load(path: Path, stage: str, goal_mode: str, per_task: bool):
    rows = [r for r in csv.DictReader(path.open()) if r["stage"] == stage and r["goal_mode"] == goal_mode]
    tasks = list(dict.fromkeys(r["task"] for r in rows))
    by = defaultdict(lambda: defaultdict(dict))  # method -> seed -> task -> (exact, cont)
    for r in rows:
        by[r["method"]][int(r["seed"])][r["task"]] = (float(r["exact_return"]), float(r["cont_return"]))
    out = {}
    for m, seeds in by.items():
        ex = np.array([[seeds[s][t][0] for t in tasks] for s in sorted(seeds)])
        co = np.array([[seeds[s][t][1] for t in tasks] for s in sorted(seeds)])
        out[m] = (ex, co) if per_task else (ex.mean(1), co.mean(1))
    return out, tasks


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--in-dir", type=Path, default=paths.CONTROL / "continuous_transfer_20261113")
    p.add_argument("--stage", default="final", choices=["final", "own"])
    p.add_argument("--goal-mode", default="predicate", choices=["predicate", "cells"])
    p.add_argument("--width", type=float, default=7.0)
    args = p.parse_args()
    plt.rcParams.update({"font.family": "STIXGeneral", "mathtext.fontset": "stix", "font.size": 8, "pdf.fonttype": 42,
                         "ps.fonttype": 42, "savefig.bbox": None, "savefig.pad_inches": 0})
    data = {s: load(args.in_dir / f"{s}.csv", args.stage, args.goal_mode, False) for s, _ in SUITES}
    n_rows = max(len(data[s][0]) for s, _ in SUITES)
    fig_h = 0.19 * n_rows + 0.95
    fig, axes = plt.subplots(1, 3, figsize=(args.width, fig_h), gridspec_kw={"left": 0.14, "right": 0.995, "top": 0.90,
                                                                             "bottom": 0.21, "wspace": 0.62})
    for ax, (suite, title) in zip(axes, SUITES):
        methods = [m for m in ORDER if m in data[suite][0]]
        y = np.arange(len(methods))
        ex = np.array([data[suite][0][m][0] for m in methods]); co = np.array([data[suite][0][m][1] for m in methods])
        se = lambda a: a.std(1, ddof=1) / np.sqrt(a.shape[1])  # noqa: E731
        ax.barh(y + 0.19, ex.mean(1), height=0.36, color=EXACT, xerr=se(ex), error_kw={"lw": 0.5, "capsize": 0}, label="finite MDP (exact)")
        ax.barh(y - 0.19, co.mean(1), height=0.36, color=CONT, xerr=se(co), error_kw={"lw": 0.5, "capsize": 0}, label="continuous state (MC)")
        ax.set_yticks(y, [PRETTY[m] for m in methods], fontsize=7)
        ax.invert_yaxis()
        worst = {"mountaincar": -200, "cartpole": -400, "acrobot_ppo": -200}[suite]
        ax.set_xlim(worst, 0)
        ax.set_xlabel("return (mean over tasks)", fontsize=7)
        ax.tick_params(axis="x", labelsize=7)
        ax.set_title(title, fontsize=8, pad=3)
        ax.axvline(0, color="black", lw=0.5)
        ax.grid(axis="x", color="#e2e2e2", lw=0.5)
        ax.set_axisbelow(True)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
        for s in ("left", "bottom"):
            ax.spines[s].set_linewidth(0.5)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=2, frameon=False, fontsize=7, bbox_to_anchor=(0.5, 0.0))
    stem = f"transfer_returns_{args.stage}_{args.goal_mode}"
    for ext in ("pdf", "png"):
        fig.savefig(args.in_dir / f"{stem}.{ext}", dpi=300)
        print("Saved", args.in_dir / f"{stem}.{ext}")


if __name__ == "__main__":
    main()
