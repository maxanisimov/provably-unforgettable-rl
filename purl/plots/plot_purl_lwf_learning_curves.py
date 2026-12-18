"""Learning curves of PURL and LwF on FrozenLake 5x5 and the three control sequences (AAAI column width, 3.3 in).

Rows: FrozenLake 5x5, MountainCar, CartPole, Acrobot. Columns: PURL (ours), LwF at its best lambda per sequence
(highest AP; FrozenLake 0.1 under the shared critic, the control suites 100, which is also Acrobot's held-out choice).
Fonts are at print size (8-9 pt), with one shared x and y label. In each
panel one curve per task: exact expected return of the greedy policy on that task during the whole sequence, normalised
as in the paper table, (J - J_low) / (J_high - J_low); mean over 10 seeds with a ±1 s.e. band. Tinted bands mark the
training stage of each task. Panel titles give AP / AIP / AF (same values as the paper table).

Sources: FrozenLake (shared critic) certified_sharedcritic_curves (PURL, greedy, delta 0.01, rho 1, --record-curves;
identical results to certified_sharedcritic) and crl_lwf_sharedcritic; control suites the metrics tree's runs/<suite>/
{Certified-0.9, LwF-100} (curve.csv, exact evaluation every 20,480 / 32,768 steps).
Writes artifacts/continual_figures_20261115/purl_lwf_learning_curves.{pdf,png}.
"""
from __future__ import annotations

import csv
import json
import sys
import warnings
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
from purl import paths  # noqa: E402
from purl.certified_crl.metrics import average_forgetting, average_performance_by_stage, final_average_performance  # noqa: E402

ART = paths.CONTROL
MET = ART / "control_crl_metrics_20261112"
FL = paths.FROZENLAKE / "runs/slippery_5x5_sequence"
OUT = ART / "continual_figures_20261115"
TASK_COLORS = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4"]  # categorical slots 1-5 (validated order)
COLUMNS = [  # (title, kind, PURL source, LwF source, LwF lambda, anchors key)
    ("FrozenLake 5x5", "fl", "certified_sharedcritic_curves", "crl_lwf_sharedcritic", "0.1", None),
    ("MountainCar", "control", "mountaincar/Certified-0.9", "mountaincar/LwF-100", "100", "mountaincar"),
    ("CartPole", "control", "cartpole/Certified-0.9", "cartpole/LwF-100", "100", "cartpole"),
    ("Acrobot", "control", "acrobot_ppo/Certified-0.9", "acrobot_ppo/LwF-100", "100", "acrobot"),
]


def metrics_from(Rs: list[np.ndarray]) -> dict:
    """Rs: per-seed normalised [stage, task] matrices."""
    out = {"AP": [], "AIP": [], "AF": []}
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for R in Rs:
            out["AP"].append(final_average_performance(R))
            out["AIP"].append(float(np.mean(average_performance_by_stage(R))))
            out["AF"].append(average_forgetting(R))
    return {k: float(np.mean(v)) for k, v in out.items()}


def load_fl(run: str):
    files = sorted((FL / run).glob("seed_*/result.json"))
    if not files:
        return None
    u = np.array(json.load(open(FL / "crl_finetune/seed_0/result.json"))["optimal_returns"])
    S, K = 1_000_000, len(u)
    curves, Rs = [], []
    for f in files:
        r = json.load(open(f))
        if "curves" not in r:
            return None
        pts = {}
        for stage, step, g in zip(r["curves"]["task"], r["curves"]["step"], r["curves"]["greedy"]):
            pts[(stage - 1) * S + int(step)] = np.array(g) / u
        R = np.array(r["returns_greedy"], float)  # [task, stage]
        for j in range(K):
            pts[(j + 1) * S] = R[:, j] / u
        curves.append(pts)
        Rs.append(R.T / u)
    return curves, Rs, S, K


def load_control(rel: str, key: str):
    anchors = json.loads((MET / "anchors.json").read_text())[key]
    b, u = np.array(anchors["baseline"]), np.array(anchors["optimum"])
    run = MET / "runs" / rel
    names = json.loads((run / "config.json").read_text())["sequence"]
    K = len(names)
    steps = json.loads((run / "config.json").read_text())["steps_per_task"]
    S = int(steps if isinstance(steps, int) else steps[0])
    curves, Rs = [], []
    for sd in sorted(run.glob("seed_*")):
        if not (sd / "done").exists():
            continue
        pts, R = {}, np.full((K, K), np.nan)
        for row in csv.DictReader(open(sd / "curve.csv")):
            v = (np.array([float(row[f"{n}_return_greedy"]) for n in names]) - b) / (u - b)
            pts[int(float(row["timesteps"]))] = v
            if row["stage"].startswith("end_"):
                R[names.index(row["stage"][4:])] = v
        curves.append(pts)
        Rs.append(R)
    return curves, Rs, S, K


def stack(curves):
    xs = sorted(set().union(*[set(c) for c in curves]))
    K = len(next(iter(curves[0].values())))
    Y = np.full((len(curves), len(xs), K), np.nan)
    for s, c in enumerate(curves):
        for i, x in enumerate(xs):
            if x in c:
                Y[s, i] = c[x]
    return np.array(xs), Y


def main() -> None:
    # AAAI: one column, 3.3 in wide; Times (STIX) at print size (8-9 pt), TrueType (Type 42) embedding, no bbox cropping.
    plt.rcParams.update({"font.family": "STIXGeneral", "mathtext.fontset": "stix", "font.size": 9,
                         "axes.titlesize": 8, "axes.labelsize": 9, "xtick.labelsize": 8, "ytick.labelsize": 8,
                         "legend.fontsize": 8.5, "pdf.fonttype": 42, "ps.fonttype": 42, "savefig.bbox": None,
                         "savefig.pad_inches": 0, "axes.linewidth": 0.5, "lines.linewidth": 1.0})
    W, H = 3.3, 5.2  # margins in inches: shared y label + row labels + ticks (left), column header + metrics (top)
    fig, axes = plt.subplots(len(COLUMNS), 2, figsize=(W, H), sharey=True,
                             gridspec_kw={"left": 0.56 / W, "right": 1 - 0.1 / W, "top": 1 - 0.38 / H,
                                          "bottom": 0.73 / H, "wspace": 0.15, "hspace": 0.39})
    # rows: sequences; columns: PURL, LwF
    for r, (title, kind, purl, lwf, lam, key) in enumerate(COLUMNS):
        for c, (method, src) in enumerate((("PURL", purl), ("LwF", lwf))):
            ax = axes[r, c]
            data = load_fl(src) if kind == "fl" else load_control(src, key)
            if data is None:
                ax.text(0.5, 0.5, "pending", transform=ax.transAxes, ha="center", va="center", color="#6e6e6e")
                continue
            curves, Rs, S, K = data
            for k in range(K):
                ax.axvspan(k * S, (k + 1) * S, color=TASK_COLORS[k], alpha=0.07, lw=0)
            for bnd in range(1, K):
                ax.axvline(bnd * S, color="#9a9a9a", lw=0.5, ls=(0, (3, 2)))
            xs, Y = stack(curves)
            for k in range(K):
                m = np.nanmean(Y[:, :, k], axis=0)
                se = np.nanstd(Y[:, :, k], axis=0, ddof=1) / np.sqrt(np.sum(~np.isnan(Y[:, :, k]), axis=0))
                ax.fill_between(xs, m - se, m + se, color=TASK_COLORS[k], alpha=0.18, lw=0)
                ax.plot(xs, m, color=TASK_COLORS[k])
            mt = metrics_from(Rs)
            ax.set_title(f"AP {mt['AP']:.2f}  AIP {mt['AIP']:.2f}  AF {mt['AF']:.2f}", pad=2.5)
            if method == "LwF":  # LwF's lambda inside the panel (lower right is empty on every sequence)
                ax.text(0.97, 0.05, fr"$\lambda = {lam}$", transform=ax.transAxes, ha="right", va="bottom", fontsize=8)
            ax.set_xlim(0, K * S)
            ax.set_xticks([k * S for k in range(K + 1)], ["0"] + [f"{k}M" for k in range(1, K + 1)])
            print(f"{title:15s} {method:5s} n={len(Rs)} AP {mt['AP']:.3f} AIP {mt['AIP']:.3f} AF {mt['AF']:.3f}")
        axes[r, 0].set_ylabel(title, fontsize=9, fontweight="bold", labelpad=3)
    for ax, method in zip(axes[0], (r"$\bf{PURL}$ (ours)", r"$\bf{LwF}$")):  # column header above the metrics line
        ax.annotate(method, xy=(0.5, 1.0), xycoords="axes fraction", xytext=(0, 13), textcoords="offset points",
                    ha="center", va="bottom", fontsize=9)
    for ax in axes.flat:
        ax.set_ylim(0, 1.0)
        ax.set_yticks([0, 0.5, 1.0], ["0", "0.5", "1"])
        ax.tick_params(length=2, width=0.5, pad=1.5)
        ax.grid(axis="y", color="#e6e6e6", lw=0.5)
        ax.set_axisbelow(True)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
    left, right = axes[0, 0].get_position().x0, axes[0, -1].get_position().x1
    top, bottom = axes[0, 0].get_position().y1, axes[-1, 0].get_position().y0
    fig.text(0.008, (top + bottom) / 2, "normalised return", rotation=90, ha="left", va="center")
    fig.text((left + right) / 2, bottom - 0.18 / H, "environment steps", ha="center", va="top")
    handles = [plt.Line2D([], [], color=col, lw=1.5, label=f"Task {k + 1}") for k, col in enumerate(TASK_COLORS)]
    fig.legend(handles=handles, loc="lower center", ncol=3, frameon=False, handlelength=1.8, columnspacing=1.4,
               labelspacing=0.3, borderpad=0.2, bbox_to_anchor=((left + right) / 2, 0.0))
    OUT.mkdir(parents=True, exist_ok=True)
    for ext in ("pdf", "png"):
        fig.savefig(OUT / f"purl_lwf_learning_curves.{ext}", dpi=300)
    print("Saved", OUT / "purl_lwf_learning_curves.pdf")


if __name__ == "__main__":
    main()
