#!/usr/bin/env python3
"""AAAI-style learning curves of PURL and the CRL baselines on the four continual sequences.

    python plot_continual_learning_curves.py [--bounds confidence|known]

Grid of panels: one row per sequence (FrozenLake 5x5, MountainCar, CartPole, Acrobot), one column per method (PURL,
LwF with its best lambda, CLEAR, GEM, A-GEM, PNN). In a panel, the curve of task i starts when task i's training stage
starts and follows the exact expected return of the greedy policy on task i through the rest of the sequence: the mean
over 10 seeds, with a shaded band of +-2 standard errors (no per-seed curves). Tasks are told apart by an ordinal grey
ramp and, at the task boundaries, by marker. Vertical lines mark the task switches.

PURL panels also show, dashed in the task's shade, the mean over seeds of each task's certified lower bound on its
expected return, from the end of the task's own stage (when it is certified) to the end of the sequence; the last task
has no later stage, so its bound covers the final policy only (a short tick at the end). --bounds confidence (default) uses the
bounds under unknown dynamics: FrozenLake's confidence sets from the PPO training transitions (joint confidence 0.95),
the control suites' confidence sets from 1M transitions per task (continual_confidence_bounds.py, joint 0.97), with a
dotted line at the worst possible return. --bounds known uses the same regions on the exact model (probability 1;
FrozenLake: the region's worst case under the true MDP, logged by continual_certified.py).

Returns: FrozenLake exact discounted return (gamma 0.98, horizon 50); MountainCar, CartPole and Acrobot exact
undiscounted 200-step return. PURL's FrozenLake runs were not evaluated during training, only at the task boundaries:
there it is drawn as markers with +-2 s.e. bars, joined by thin lines. A method without runs on a sequence is a grey
placeholder panel. LwF's lambda is the one with the best final average performance (normalised greedy AP) per sequence.

AAAI format (continual_figure_data.RC_PARAMS): saved at the full text width (7.0 in) with no scaling needed, STIX
(Times) fonts embedded as TrueType, 8 pt labels, 7 pt ticks and legend. Writes
continual_figures_20261110/learning_curves_<all|sequence>[_known].{pdf,png}.
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.patches import Patch, Rectangle  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from purl.plots import continual_figure_data as D  # noqa: E402

plt.rcParams.update(D.RC_PARAMS)

SEQUENCES = ("frozenlake", "mountaincar", "cartpole", "acrobot")
METHODS = ("purl", "lwf", "clear", "gem", "agem", "pnn")
TITLES = {"purl": "PURL (ours)", "lwf": "LwF (best $\\lambda$)", "clear": "CLEAR", "gem": "GEM", "agem": "A-GEM",
          "pnn": "PNN"}
# Method identity colours from continual_figure_data (user's continual-learning palette). PNN has no colour in that
# palette yet: PROVISIONAL brown, to be confirmed.
COLORS = {"purl": D.METHOD_COLORS["ours"], "lwf": D.METHOD_COLORS["lwf"], "clear": D.METHOD_COLORS["clear"],
          "gem": D.METHOD_COLORS["gem"], "agem": D.METHOD_COLORS["agem"], "pnn": "#8a5a2b"}
TASK_SHADES = ["#0b0b0b", "#3b3a38", "#64635f", "#8a8984", "#aeada8"]  # ordinal: task 1 darkest
TASK_MARKERS = ["o", "s", "^", "D", "v"]
FL = D.FROZENLAKE
SAC_MC, SAC_D, PPO_D = (D.ARTIFACTS / "voloshin_mountaincar_continual_sac", D.ARTIFACTS / "discrete_continual_sac",
                        D.ARTIFACTS / "discrete_continual_ppo")
RUNS = {
    "frozenlake": {"purl": FL / "certified_box3000_rerun", "clear": FL / "crl_clear", "gem": FL / "crl_gem",
                   "agem": FL / "crl_agem", "pnn": FL / "crl_pnn"},
    "mountaincar": {"purl": SAC_MC / "sac_certified_rho0.9_taskid_1m_20261106",
                    "clear": SAC_MC / "sac_clear_taskid_1m_20261106", "gem": SAC_MC / "sac_gem_taskid_1m_20261112",
                    "agem": SAC_MC / "sac_agem_taskid_1m_20261112"},
    "cartpole": {"purl": SAC_D / "cartpole_certified0.9_te0.5_1m_20261108",
                 "clear": SAC_D / "cartpole_clear_te0.5_1m_20261108",
                 "gem": SAC_D / "cartpole_gem_te0.5_1m_20261112", "agem": SAC_D / "cartpole_agem_te0.5_1m_20261112"},
    "acrobot": {"purl": PPO_D / "acrobot_ppo_certified_1m_20261109", "clear": PPO_D / "acrobot_ppo_clear_1m_20261109",
                "gem": PPO_D / "acrobot_ppo_gem_1m_20261109", "agem": PPO_D / "acrobot_ppo_agem_1m_20261109"},
}
LWF = {
    "frozenlake": {0.1: FL / "crl_lwf", 1: FL / "crl_lwf_lambda1", 10: FL / "crl_lwf_lambda10",
                   100: FL / "crl_lwf_lambda100"},
    "mountaincar": {0.1: SAC_MC / "sac_lwf_lambda0.1_taskid_1m_20261112", 1: SAC_MC / "sac_lwf_lambda1_taskid_1m_20261106",
                    10: SAC_MC / "sac_lwf_lambda10_taskid_1m_20261106",
                    100: SAC_MC / "sac_lwf_lambda100_taskid_1m_20261106"},
    "cartpole": {0.1: SAC_D / "cartpole_lwf0.1_te0.5_1m_20261112", 1: SAC_D / "cartpole_lwf1_te0.5_1m_20261108",
                 100: SAC_D / "cartpole_lwf100_te0.5_1m_20261108"},
    "acrobot": {0.1: PPO_D / "acrobot_ppo_lwf0.1_1m_20261112", 1: PPO_D / "acrobot_ppo_lwf1_1m_20261109",
                100: PPO_D / "acrobot_ppo_lwf100_1m_20261109"},
}
# --mountaincar budget1.17m: the MountainCar runs with the per-task budget SAC_STEPS_PER_TASK (300k/200k/640k steps,
# 2026-11-13) instead of 1M steps per task, with their own confidence-set bounds (confidence_bounds/budget1.17m).
MC_BUDGET = "budget1.17m_20261113"
MC_BUDGET_RUNS = {m: SAC_MC / f"sac_{d}_taskid_{MC_BUDGET}" for m, d in {
    "purl": "certified_rho0.9", "clear": "clear", "gem": "gem", "agem": "agem"}.items()}
MC_BUDGET_LWF = {lam: SAC_MC / f"sac_lwf_lambda{lam:g}_taskid_{MC_BUDGET}" for lam in (0.1, 1, 10, 100)}
MC_BUDGET_BOUNDS = D.OUT / "confidence_bounds" / "budget1.17m"
CONFIDENCE_CSV = D.OUT / "confidence_bounds.csv"
SEEDS = list(D.SEEDS)


# ---------------------------------------------------------------------------
# Loading: every run gives x (environment steps, millions) and Y[seed, checkpoint, task], plus stage boundaries
# ---------------------------------------------------------------------------
def complete(run: Path) -> bool:
    if run.parent == FL.parent or str(run).startswith(str(FL)):
        return all((run / f"seed_{s}/result.json").exists() for s in SEEDS)
    return all((run / f"seed_{s}/done").exists() for s in SEEDS)


def load_frozenlake(run: Path) -> dict:
    """Continual-evaluation curves of a FrozenLake baseline: initial, every 20,480 steps, and each stage end."""
    Ys, x = [], None
    for s in SEEDS:
        r = json.loads((run / f"seed_{s}/result.json").read_text())
        K = len(r["tasks"])
        steps = [t["interactions"] for t in r["tasks"]]
        starts = np.concatenate([[0], np.cumsum(steps)])
        c = r["curves"]
        R = np.array(r["returns_greedy"])  # R[i][j]: task i after stage j
        pts = [(0.0, np.array(r["initial_returns_greedy"]))]
        pts += [(starts[t - 1] + st, np.array(g)) for t, st, g in zip(c["task"], c["step"], c["greedy"])]
        pts += [(starts[j + 1], R[:, j]) for j in range(K)]
        pts = sorted({p[0]: p for p in pts}.values(), key=lambda p: p[0])  # a stage end overrides a coinciding checkpoint
        xs = np.array([p[0] for p in pts]) / 1e6
        if x is not None and not np.array_equal(x, xs):
            raise ValueError(f"{run}: seeds have different checkpoints")
        x = xs
        Ys.append(np.stack([p[1] for p in pts]))
    return {"x": x, "Y": np.stack(Ys), "starts": starts / 1e6, "markers_only": False}


def load_frozenlake_boundaries(run: Path) -> dict:
    """PURL on FrozenLake: evaluated only at the task boundaries (initial and after every stage)."""
    Ys, starts = [], None
    for s in SEEDS:
        r = json.loads((run / f"seed_{s}/result.json").read_text())
        K = len(r["tasks"])
        starts = np.concatenate([[0], np.cumsum([t["ppo_steps"] for t in r["tasks"]])]) / 1e6
        R = np.array(r["returns_greedy"])
        init = r.get("initial_returns_greedy")
        if init is None:  # continual_certified.py does not log it: same seeded actor as the baselines
            init = json.loads((FL / f"crl_finetune/seed_{s}/result.json").read_text())["initial_returns_greedy"]
        Ys.append(np.vstack([np.array(init)[None], R.T]))
    return {"x": starts, "Y": np.stack(Ys), "starts": starts, "markers_only": True}


def load_control(run: Path) -> dict:
    config = json.loads((run / "config.json").read_text())
    names, Ys, x = config["sequence"], [], None
    for s in SEEDS:
        with (run / f"seed_{s}/curve.csv").open() as handle:
            rows = list(csv.DictReader(handle))
        xs = np.array([float(r["timesteps"]) for r in rows]) / 1e6
        if x is not None and not np.array_equal(x, xs):
            raise ValueError(f"{run}: seeds have different checkpoints")
        x = xs
        Ys.append(np.array([[float(r[f"{n}_return_greedy"]) for n in names] for r in rows]))
    steps = config["steps_per_task"]  # one budget for every task, or one per task
    steps = [steps] * len(names) if isinstance(steps, int) else steps
    starts = np.concatenate([[0], np.cumsum(steps)]) / 1e6
    return {"x": x, "Y": np.stack(Ys), "starts": starts, "markers_only": False}


def load(seq: str, run: Path, method: str) -> dict:
    if seq == "frozenlake":
        return load_frozenlake_boundaries(run) if method == "purl" else load_frozenlake(run)
    return load_control(run)


def final_ap(seq: str, data: dict) -> float:
    """Mean over seeds of the normalised final average performance."""
    final = data["Y"][:, -1, :]
    if seq == "frozenlake":
        b, u = np.zeros(final.shape[1]), np.array(json.loads((FL / "crl_finetune/seed_0/result.json").read_text())[
            "optimal_returns"])
    else:
        a = D.control_anchors()[seq]
        b, u = np.array(a["baseline"]), np.array(a["optimum"])
    return float(((final - b) / (u - b)).mean())


def certified_bounds(seq: str, source: str) -> np.ndarray:
    """Per seed and task, PURL's certified lower bound (nan where none)."""
    if seq == "frozenlake":
        out = []
        for s in SEEDS:
            r = json.loads((RUNS["frozenlake"]["purl"] / f"seed_{s}/result.json").read_text())
            if source == "confidence":
                out.append(r["guaranteed"])
            else:  # the certified region's worst case under the true MDP, at the stage the task was certified
                # a task with no certified region keeps the trivial bound 0 (as its guarantee in the confidence case)
                out.append([next((e["true_model_value"] for e in t["region_certificates"] if e["task"] == i + 1), 0.0)
                            for i, t in enumerate(r["tasks"])])
        return np.array(out, dtype=float)
    key = "bound_confidence" if source == "confidence" else "bound_known"
    if seq == "mountaincar" and RUNS["mountaincar"]["purl"] == MC_BUDGET_RUNS["purl"]:
        paths = sorted(MC_BUDGET_BOUNDS.glob("mountaincar_seed*.csv"))
        if len(paths) != len(SEEDS):
            raise FileNotFoundError(f"{MC_BUDGET_BOUNDS}: {len(paths)} of {len(SEEDS)} seeds bounded")
        source_rows = [r for path in paths for r in csv.DictReader(path.open())]
    else:
        source_rows = list(csv.DictReader(CONFIDENCE_CSV.open()))
    rows = [r for r in source_rows if r["sequence"] == seq and r["gamma"] == "1.0"
            and int(r["transitions"]) == D.CONFIDENCE_TRANSITIONS]
    K = len(D.control_anchors()[seq]["tasks"])
    out = np.full((len(SEEDS), K), np.nan)
    for r in rows:
        out[SEEDS.index(int(r["seed"])), int(r["task_index"])] = float(r[key])
    return out


def two_se(Y: np.ndarray) -> np.ndarray:
    return 2 * Y.std(0, ddof=1) / np.sqrt(Y.shape[0])


# ---------------------------------------------------------------------------
# Drawing
# ---------------------------------------------------------------------------
def collect(source: str, sequences=SEQUENCES) -> dict:
    data = {}
    for seq in sequences:
        data[seq] = {"methods": {}, "notes": {}}
        lwf_scores = {}
        for lam, run in LWF[seq].items():
            if complete(run):
                d = load(seq, run, "lwf")
                lwf_scores[lam] = (final_ap(seq, d), d)
        if lwf_scores:
            lam = max(lwf_scores, key=lambda k: lwf_scores[k][0])
            data[seq]["methods"]["lwf"] = lwf_scores[lam][1]
            data[seq]["notes"]["lwf"] = f"$\\lambda{{=}}{lam:g}$"
            data[seq]["lwf_scores"] = {k: v[0] for k, v in lwf_scores.items()}
        for method, run in RUNS[seq].items():
            if complete(run):
                data[seq]["methods"][method] = load(seq, run, method)
            elif run.exists():
                data[seq]["notes"][method] = "running"
        data[seq]["bounds"] = certified_bounds(seq, source)
    return data


def draw(data: dict, sequences: list[str], path: Path, source: str) -> None:
    n_rows = len(sequences)
    height = 0.72 + 1.0 * n_rows
    fig, axes = plt.subplots(n_rows, len(METHODS), figsize=(D.TEXT_WIDTH, height), layout="constrained",
                             squeeze=False, sharex="row", sharey="row")
    fig.get_layout_engine().set(w_pad=0.08, h_pad=0.04, wspace=0.03, hspace=0.06)
    max_tasks, show_floor = 0, False
    for row, seq in enumerate(sequences):
        entry = data[seq]
        K = len(D.control_anchors()[seq]["tasks"]) if seq != "frozenlake" else 5
        max_tasks = max(max_tasks, K)
        bounds = entry["bounds"]
        any_run = next(iter(entry["methods"].values()))
        starts = any_run["starts"]
        x_end = starts[-1]
        floor = D.WORST_RETURN[seq] if seq == "frozenlake" else D.control_anchors()[seq]["baseline"][0]
        values = [np.nanmin(m["Y"].mean(0)) for m in entry["methods"].values()] + \
                 [np.nanmax(m["Y"].mean(0)) for m in entry["methods"].values()] + list(np.nanmean(bounds, 0))
        if source == "confidence" and seq != "frozenlake":
            values.append(floor)
            show_floor = True
        lo, hi = min(values), max(values)
        pad = 0.07 * (hi - lo)
        for col, method in enumerate(METHODS):
            ax = axes[row, col]
            ax.set_xlim(0, x_end)
            ax.set_ylim(lo - pad, hi + pad)
            ax.set_xticks(starts, [f"{v:.2f}".rstrip("0").rstrip(".") for v in starts])  # e.g. 1, 0.31, 1.17
            ax.grid(axis="y", color=D.GRID, lw=0.4, zorder=0)
            for b in starts[1:-1]:
                ax.axvline(b, color=D.GRID, lw=0.6, zorder=0)
            if row == 0:
                ax.set_title(TITLES[method], pad=4)
            ax.add_patch(Rectangle((0, 1.0), 1, 0.035, transform=ax.transAxes, facecolor=COLORS[method],
                                   edgecolor="none", clip_on=False, zorder=3))
            if method not in entry["methods"]:
                ax.set_facecolor(D.PLACEHOLDER)
                ax.text(0.5, 0.5, "running" if entry["notes"].get(method) == "running" else "not run",
                        transform=ax.transAxes, ha="center", va="center", color=D.MUTED, fontsize=7, style="italic")
                continue
            d = entry["methods"][method]
            x, Y = d["x"], d["Y"]
            mean, band = Y.mean(0), two_se(Y)
            for i in range(K):
                shade = TASK_SHADES[i]
                if d["markers_only"]:  # PURL on FrozenLake: rows = initial, after stage 1..K
                    idx = np.arange(i, K + 1)
                    ax.errorbar(x[idx], mean[idx, i], yerr=band[idx, i], color=shade, lw=0.6, ls=(0, (1, 1)),
                                marker=TASK_MARKERS[i], ms=2.6, mew=0.4, mec="white", elinewidth=0.6, capsize=1.2,
                                capthick=0.5, zorder=4)
                else:
                    keep = x >= starts[i] - 1e-9
                    ax.fill_between(x[keep], (mean - band)[keep, i], (mean + band)[keep, i], color=shade,
                                    alpha=0.22, lw=0, zorder=2)
                    ax.plot(x[keep], mean[keep, i], color=shade, lw=0.85, zorder=3)
                    at = [np.argmin(np.abs(x - s)) for s in starts[i + 1:]]  # markers at the stage ends
                    ax.plot(x[at], mean[at, i], ls="none", marker=TASK_MARKERS[i], ms=2.6, mew=0.4, mfc=shade,
                            mec="white", zorder=4)
                if method == "purl":
                    bound = np.nanmean(bounds[:, i])
                    if np.isnan(bound):
                        continue
                    if i == K - 1:  # the last task has no later stage: its bound covers the final policy
                        ax.plot([x_end - 0.06 * x_end, x_end], [bound] * 2, color=shade, lw=0.9, ls=(0, (2, 1)),
                                zorder=5, clip_on=False)
                    else:
                        ax.plot([starts[i + 1], x_end], [bound] * 2, color=shade, lw=0.9, ls=(0, (3, 1.6)),
                                zorder=5)
            if source == "confidence" and seq != "frozenlake":
                ax.axhline(floor, color=D.MUTED, lw=0.7, ls=(0, (1, 1.5)), zorder=1)
            if method == "lwf":
                ax.text(0.985, 0.04, entry["notes"]["lwf"], transform=ax.transAxes, ha="right", va="bottom",
                        fontsize=D.MIN_FONT, color=D.MUTED, zorder=6,
                        bbox={"facecolor": "white", "edgecolor": "none", "pad": 0.6, "alpha": 0.85})
        name, learner = D.SEQUENCE_LABELS[seq]
        unit = "return, $\\gamma = 0.98$" if seq == "frozenlake" else "return (200 steps)"
        axes[row, 0].set_ylabel(f"{name} ({learner})\n{unit}", fontsize=7, labelpad=2)
    fig.supxlabel("Environment steps (millions); vertical lines: task switches", fontsize=8)
    handles = [Line2D([], [], color=TASK_SHADES[i], lw=0.85, marker=TASK_MARKERS[i], ms=2.6, mec="white", mew=0.4,
                      label=f"Task {i + 1}") for i in range(max_tasks)]
    handles.append(Patch(facecolor=TASK_SHADES[2], alpha=0.22, edgecolor="none", label="$\\pm$2 s.e."))
    handles.append(Line2D([], [], color=D.MUTED, lw=0.9, ls=(0, (3, 1.6)), label="Certified lower bound (PURL)"))
    if show_floor:
        handles.append(Line2D([], [], color=D.MUTED, lw=0.7, ls=(0, (1, 1.5)), label="Worst possible return"))
    fig.legend(handles=handles, loc="outside upper center", ncol=len(handles), handlelength=1.8, columnspacing=1.0)
    for ext in ("pdf", "png"):  # not with_suffix: tags such as budget1.17m contain dots
        fig.savefig(path.parent / f"{path.name}.{ext}")
    check_inside(fig, path)
    plt.close(fig)
    print(f"wrote {path}.pdf and .png")


def check_inside(fig, path: Path) -> None:
    """Fail if any drawn artist extends past the figure edges (clipped labels in the PDF)."""
    renderer = fig.canvas.get_renderer()
    box = fig.get_tightbbox(renderer)
    w, h = fig.get_size_inches()
    if box.x0 < -1e-3 or box.y0 < -1e-3 or box.x1 > w + 1e-3 or box.y1 > h + 1e-3:
        raise RuntimeError(f"{path}: content {box} extends past the {w} x {h} in figure")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--bounds", choices=("confidence", "known"), default="confidence")
    parser.add_argument("--mountaincar", choices=("1m", "budget1.17m"), default="1m",
                        help="budget1.17m: MountainCar runs with the per-task budget (writes *_budget1.17m files)")
    args = parser.parse_args()
    suffix = "" if args.bounds == "confidence" else "_known"
    if args.mountaincar == "budget1.17m":
        RUNS["mountaincar"] = MC_BUDGET_RUNS
        LWF["mountaincar"] = MC_BUDGET_LWF
        SEQUENCES_DRAWN = ("mountaincar",)
        suffix = "_budget1.17m" + suffix
    else:
        SEQUENCES_DRAWN = SEQUENCES
    data = collect(args.bounds, SEQUENCES_DRAWN)
    for seq in SEQUENCES_DRAWN:
        print(f"{seq}: methods {sorted(data[seq]['methods'])}; notes {data[seq]['notes']}; "
              f"LwF AP by lambda {({k: round(v, 3) for k, v in data[seq].get('lwf_scores', {}).items()})}")
    if len(SEQUENCES_DRAWN) > 1:
        draw(data, list(SEQUENCES_DRAWN), D.OUT / f"learning_curves_all{suffix}", args.bounds)
    for seq in SEQUENCES_DRAWN:
        draw(data, [seq], D.OUT / f"learning_curves_{seq}{suffix}", args.bounds)


if __name__ == "__main__":
    main()
