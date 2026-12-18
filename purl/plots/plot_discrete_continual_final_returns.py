#!/usr/bin/env python3
"""AAAI-style bar chart: discounted return of the final policy (after the whole task sequence) on every task, per method,
with the certified lower bound of certified retention.

    python plot_discrete_continual_final_returns.py --suite cartpole [--gamma 0.99]

Bars: exact expected discounted return (gamma 0.99, SAC's training discount, 200-step horizon) of each method's final
greedy policy (``model_after_<last task>.pt``) on each task's exact model, mean ± s.e. over 10 seeds; "Mean" averages
over the tasks per seed first. The black segment on each certified-retention bar is its certified lower bound (mean
over seeds): the robust discounted value over the final certified region for the earlier tasks, and the certificate
of the final actor itself for the last task (the method boxes no region after it). The bound holds for every greedy
policy in the region; the method certifies the undiscounted return, and the discounted bound is computed over the
same certified action sets.

Style as ``continual_final_bars_aaai.py`` (FrozenLake): single column (3.33 in), STIX fonts, TrueType, no title.
Colours (user choice 2026-11-09, following that figure): certified retention blue, solid; LwF lambda 1 aqua, LwF
lambda 100 yellow, CLEAR magenta, plain SAC orange, all hatched (aqua, yellow and magenta are below 3:1 on white).
Dataviz reference slots, validated in the drawn order ours, SAC, LwF 1, LwF 100, CLEAR (adjacent CVD dE >= 9.1,
normal vision >= 19.6; orange next to yellow or magenta fails the normal-vision floor). Writes final_returns.csv (per seed and task)
and the figure to artifacts/discrete_continual_sac/final_returns_<suite>_20261109/.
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
from matplotlib import patheffects  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
from purl import paths  # noqa: E402

from purl.experiments import mountaincar_certified_retention as M  # noqa: E402
from purl.experiments import run_discrete_continual_rl as runner  # noqa: E402

RUNS = paths.CONTROL / "discrete_continual_sac"
COLUMN = 3.33
BLUE, AQUA, YELLOW, MAGENTA, ORANGE, INK, GRID = "#2a78d6", "#1baf7a", "#eda100", "#e87ba4", "#eb6834", "#0b0b0b", "#d9d8d3"
MUTED = "#52514e"  # error bars, so they do not look like the black bound marker
# (label, run prefix, colour, hatch), drawn in this order
METHODS = [  # orange may only touch blue or aqua (normal-vision dE < 15 against yellow and magenta)
    ("Certified retention (ours)", "certified0.9", BLUE, None),
    ("SAC", "plain", ORANGE, "////"),
    (r"LwF ($\lambda = 1$)", "lwf1", AQUA, "\\\\\\\\"),
    (r"LwF ($\lambda = 100$)", "lwf100", YELLOW, "...."),
    ("CLEAR", "clear", MAGENTA, "xxxx"),
]
RUN_SUFFIX = {"cartpole": "te0.5_1m_20261108", "acrobot": "te0.5_amax20_1m_20261108"}
plt.rcParams.update({
    "font.family": "STIXGeneral", "mathtext.fontset": "stix", "font.size": 8, "axes.labelsize": 8,
    "xtick.labelsize": 7, "ytick.labelsize": 7, "legend.fontsize": 7, "axes.linewidth": 0.6,
    "xtick.major.width": 0.6, "ytick.major.width": 0.6, "xtick.major.size": 2.5, "ytick.major.size": 2.5,
    "axes.spines.top": False, "axes.spines.right": False, "legend.frameon": False, "pdf.fonttype": 42,
    "ps.fonttype": 42, "savefig.dpi": 600, "hatch.linewidth": 0.5,
})


def compute(suite_name: str, gamma: float, out: Path) -> list[dict]:
    torch.set_num_threads(1)
    suite = runner.load_suite(suite_name)
    feats = runner.feature_table(suite, "onehot")
    S, names = suite.n_states, [t.name for t in suite.tasks]
    models = [M.ExactTaskModel.from_task_model(suite.model(k)) for k in range(len(names))]
    xs = [torch.tensor(feats[k * S:(k + 1) * S]).double()[m.live] for k, m in enumerate(models)]

    def robust(m, allowed_live):
        allowed = torch.ones(m.n_states, m.n_actions, dtype=torch.bool)
        allowed[m.live] = allowed_live
        L = torch.zeros(m.n_states, dtype=torch.float64)
        for _ in range(m.horizon):
            Q = m.reward + gamma * (m.P @ L).reshape(m.n_states, m.n_actions)
            L = torch.where(m.terminal, 0.0, torch.where(allowed, Q, math.inf).min(-1).values)
        return float(m.mu @ L)

    def exact(m, probs_live):
        probs = torch.zeros(m.n_states, m.n_actions, dtype=torch.float64)
        probs[m.live] = probs_live
        V = torch.zeros(m.n_states, dtype=torch.float64)
        for _ in range(m.horizon):
            Q = m.reward + gamma * (m.P @ V).reshape(m.n_states, m.n_actions)
            V = torch.where(m.terminal, 0.0, (probs * Q).sum(-1))
        return float(m.mu @ V)

    rows = []
    for label, prefix, _, _ in METHODS:
        run = RUNS / f"{suite_name}_{prefix}_{RUN_SUFFIX[suite_name]}"
        for seed in range(10):
            d = run / f"seed_{seed}"
            state = torch.load(d / f"model_after_{names[-1]}.pt")
            actor = torch.nn.Sequential(torch.nn.Linear(feats.shape[1], 64), torch.nn.ReLU(), torch.nn.Linear(64, 64),
                                        torch.nn.ReLU(), torch.nn.Linear(64, suite.n_actions))
            actor.load_state_dict(state["actor"])
            theta = [p.detach().double() for p in actor.parameters()]
            region = torch.load(d / f"region_after_{names[-2]}.pt") if prefix.startswith("certified") else None
            for k, (n, m, x) in enumerate(zip(names, models, xs)):
                with torch.no_grad():
                    greedy = torch.nn.functional.one_hot(actor(x.float()).argmax(1), suite.n_actions).double()
                bound = float("nan")
                if region is not None:
                    lo, hi = ([t.double() for t in region[key]] for key in ("lower", "upper"))
                    allowed = M.greedy_allowed(lo, hi, x) if k < len(names) - 1 else M.greedy_allowed(theta, theta, x)
                    bound = robust(m, allowed)
                ret = exact(m, greedy)
                if bound == bound:
                    assert bound <= ret + 1e-9, (label, seed, n)
                rows.append({"method": label, "seed": seed, "task": n, "discounted_return": ret,
                             "certified_lower_bound": bound})
    out.mkdir(parents=True, exist_ok=True)
    with (out / "final_returns.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    return rows


def plot(rows: list[dict], suite_name: str, gamma: float, out: Path) -> None:
    names = list(dict.fromkeys(r["task"] for r in rows))
    seeds = sorted({r["seed"] for r in rows})

    def table(label: str, key: str) -> np.ndarray:  # [seeds, tasks + 1]
        T = np.array([[next(r[key] for r in rows if r["method"] == label and r["seed"] == s and r["task"] == n)
                       for n in names] for s in seeds])
        return np.column_stack([T, T.mean(1)])

    fig, ax = plt.subplots(figsize=(COLUMN, 2.35), layout="constrained")
    fig.get_layout_engine().set(w_pad=0.05, h_pad=0.05)
    K1 = len(names) + 1
    width = 0.16
    pos = np.arange(K1) + np.r_[np.zeros(K1 - 1), 0.35]
    offsets = (np.arange(len(METHODS)) - (len(METHODS) - 1) / 2) * width
    lowest = 0.0
    for (label, _, color, hatch), off in zip(METHODS, offsets):
        R = table(label, "discounted_return")
        mean, se = R.mean(0), R.std(0, ddof=1) / np.sqrt(len(R))
        lowest = min(lowest, float((mean - se).min()))
        ax.bar(pos + off, mean, width, yerr=se, color=color, edgecolor="white", linewidth=0.4, hatch=hatch,
               label=label, zorder=2, error_kw={"elinewidth": 0.6, "capsize": 1.2, "capthick": 0.6, "ecolor": MUTED})
        if label.startswith("Certified"):
            for p, g in zip(pos + off, table(label, "certified_lower_bound").mean(0)):
                ax.plot([p - 0.65 * width, p + 0.65 * width], [g, g], color=INK, lw=1.6, solid_capstyle="butt", zorder=4,
                        path_effects=[patheffects.withStroke(linewidth=2.6, foreground="white")])
                lowest = min(lowest, float(g))
    ax.axhline(0, color=INK, lw=0.6, zorder=1)
    ax.set_ylim(math.floor(lowest / 20) * 20 - 5, 0)
    ax.set_ylabel(rf"Discounted return ($\gamma = {gamma:g}$)")
    ax.grid(axis="y", color=GRID, lw=0.4, zorder=0)
    ax.tick_params(axis="x", length=0)
    ax.spines["bottom"].set_visible(False)
    ax.xaxis.set_ticks_position("top")
    ax.set_xticks(pos, [n.replace("_", " ") for n in names] + ["Mean"])
    ax.plot([], [], color=INK, lw=1.6, label="Certified lower bound")
    handles, labels = ax.get_legend_handles_labels()
    order = [METHODS[0][0], "Certified lower bound"] + [m[0] for m in METHODS[1:]]  # filled column by column
    fig.legend([handles[labels.index(k)] for k in order], order, loc="outside lower center", ncol=3,
               handlelength=1.6, columnspacing=1.0)
    for ext in ("pdf", "png"):
        fig.savefig(out / f"final_returns_bars_{suite_name}.{ext}")
    plt.close(fig)
    print(f"wrote {out}/final_returns_bars_{suite_name}.pdf and .png")
    for label, *_ in METHODS:
        R = table(label, "discounted_return")
        G = table(label, "certified_lower_bound")
        print(f"{label:28s}", "  ".join(f"{n}: {m:7.2f}" for n, m in zip(names + ["mean"], R.mean(0))),
              "" if np.isnan(G).all() else "| bound " + "  ".join(f"{g:7.2f}" for g in G.mean(0)))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--suite", choices=tuple(RUN_SUFFIX), default="cartpole")
    parser.add_argument("--gamma", type=float, default=0.99)
    args = parser.parse_args()
    out = RUNS / f"final_returns_{args.suite}_20261109"
    rows = compute(args.suite, args.gamma, out)
    plot(rows, args.suite, args.gamma, out)


if __name__ == "__main__":
    main()
