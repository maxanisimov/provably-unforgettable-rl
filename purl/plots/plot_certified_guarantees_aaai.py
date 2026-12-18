#!/usr/bin/env python3
"""AAAI bar chart: the final policy's scaled return on every task, then AP, AIP and AF, each with its certified bounds
under an unknown MDP (black) and a known MDP (light blue).

    python plot_certified_guarantees_aaai.py [--layout column|text]                       # default: unknown-MDP runs
    python plot_certified_guarantees_aaai.py --control posthoc [--transitions 64000000] [--data old|new]

One panel per sequence (FrozenLake 5x5, Acrobot, MountainCar, CartPole), our certified method only.
--control runs (the default since 2026-12-17): the control suites' runs certified without the true MDP
(--certificate-model confidence: every certificate during training on a confidence set of transitions, reward, goal
set and start distribution learned from 1B transitions per task at temperature 64; delta 0.01 per task). Achieved
returns are those runs' (exact evaluation); the unknown-MDP bounds are their confidence_metrics (the region after
task i under task i's set for every stage k >= i, the final actor itself for the last task). For MountainCar and
CartPole, whose bounds are tighter from the saved actors' own data, each entry is the tightest over the sets of
METRIC_SETS: the run's own (temperature 64) and fresh 1B rollouts at temperature 1 (continual_confidence_metrics.py
--temperature 1); bounds from two sets per task hold jointly only with a union bound, probability >= 1 - 2 K delta
= 0.94 for those panels (0.97 for Acrobot); the known-MDP bounds the
same regions on the exact model (certificates.json exact_model_value). AF is bounded above by mean_{i<K-1} (P_i -
l_{K-1,i}) with P_i an upper bound on task i's peak return: under the unknown MDP the largest confidence-set upper
bound on the return of the actor saved after any task l >= i (continual_confidence_metrics stage_upper), so no part of
the bound uses the true MDP; under the known MDP the exact peak. FrozenLake keeps its run's own unknown-MDP
certificates, but has no peak upper bounds: its unknown-MDP AF bound caps the peaks at the optimum (1), its known-MDP
AF bound uses the exact peaks. The earlier figure (control suites post hoc, below) is kept as
certified_guarantees_bars_posthoc64M[_textwidth].
--bounds final (the default since 2026-12-17; --bounds regions gives the region figure above, kept as
certified_guarantees_bars_regions[_textwidth]): every black marker is a guarantee on the policies themselves rather than
on the certified regions. Per task and AP: the certified lower bound on the FINAL policy (its point box) under task i's
confidence set; AIP: per stage k the best bound on the stage-k actor (its own certificate on task k, else the region
after task i); AF: peak upper bound minus the final policy's bound. Each entry takes the tightest of FINAL_SETS,
chosen by its mean over seeds and used for every seed (a union bound over the candidates: probability >= 1 - (sets) K
delta). Since 2026-12-18 every set respects the continual protocol: task i's data are rollouts in task i of the actor
saved after task i, never of a later actor (task i is gone once the sequence moves on). MountainCar and CartPole: one
set, 12B transitions per task at temperature 0.1 from three independent 4B collections (confidence_control_runs_20261216/
tighten_20261218/compliant_bounds.py); Acrobot: the run's own 1B at temperature 64. Both with the time-uniform count
bound, so every panel holds with probability >= 0.97 (FrozenLake 0.95, its training transitions;
final_policy_bounds.py). The earlier arm F (24B, half of it rollouts of the final actor in T1 and T2, pooled with
same-seed collections) broke the protocol and is no longer used. FINAL_SETS_1B keeps the earlier choice among the 1B
sets. Known-MDP markers: the same policies'
certificates on the exact model, the robust value of each actor's point box (for the final policy as computed by
continual_confidence_metrics, else its exact greedy return), which for a greedy policy is its exact return, so they
sit at the top of the bars; the AF one is exact peaks minus exact final returns. The chosen data per entry go to
certified_guarantees_bars_settings.md.
--control posthoc (the figure before 2026-12-17; regions only):
- Bars: mean ± s.e. over 10 seeds of the scaled expected return (R - b_i) / (u_i - b_i) of the final greedy policy on
  task i, then AP, AIP and AF of the scaled return matrix (certified_crl.metrics definitions; AF peaks over the
  stages after a task was trained). b_i is the worst possible return and u_i the exact optimum: FrozenLake b = 0 and
  discounted returns (γ 0.98); the control suites undiscounted 200-step returns with control_crl_metrics_20261112's
  anchors, the scaling of the AP / AIP / AF tables.
- Bounds: the robust value of the certified region on task i, scaled and clipped at 0 per seed, then averaged.
  * Unknown MDP: over a confidence set of the task's MDP (δ = 0.01 per task; jointly 0.95 for FrozenLake's 5 tasks,
    0.97 for the 3-task suites). FrozenLake: the run's own certificates from its PPO training transitions, per stage
    (result.json region_certificates); a task the run left uncertified (its policy had nothing to retain) gets the
    trivial bound 0, as in certified_metric_bounds.py. Control suites: continual_confidence_bounds.py at --transitions (τ = 1),
    region after task i for every stage k >= i, the final actor itself for the last task.
  * Known MDP: the same regions on the exact model (probability 1).
  AP and AIP are non-decreasing in every entry, so the bounds substitute the per-entry bounds. AF is bounded from
  above: every peak is at most 1 (the optimum), so AF <= mean_{i<K-1} (1 - l_{K-1,i}).
AAAI column width by default (3.3125 x 2.75 in, 2 x 2 panels, 7 / 6 pt); --layout text gives one row at the text width
(7.0 x 1.95 in, figure*, 8 / 7 pt, suffix _textwidth). STIX fonts embedded as TrueType. Writes
certified_guarantees_bars[_<tag>].{pdf,png} and the table view .csv to continual_figures_20261110/.
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.patheffects as pe  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1]))
from purl.plots import continual_figure_data as D  # noqa: E402

from purl.certified_crl.metrics import average_forgetting, loaders  # noqa: E402

CB = D.OUT / "confidence_bounds"
METRICS = D.ARTIFACTS / "control_crl_metrics_20261112"
SEEDS = range(10)
OURS, UNKNOWN, KNOWN = D.METHOD_COLORS["ours"], D.INK, "#56b4e9"  # light blue: validated against the bar blue
SUITES = [("frozenlake", "FrozenLake 5×5"), ("acrobot", "Acrobot"), ("mountaincar", "MountainCar"),
          ("cartpole", "CartPole")]  # panel order: row 1 FrozenLake, Acrobot; row 2 MountainCar, CartPole
FL_RUN = "certified_sharedcritic"  # PURL in Table 2 / Figure 4 (one critic across the sequence, AP 0.729)
CONTROL_RUNS = {"mountaincar": "mountaincar", "cartpole": "cartpole", "acrobot": "acrobot_ppo"}
METRIC_SETS = {  # confidence_metrics folders per suite: the run's own data, then fresh rollouts (tightest per entry)
    "mountaincar": ("confidence_metrics", "confidence_metrics_tau1"),
    "cartpole": ("confidence_metrics", "confidence_metrics_tau1"),
    "acrobot": ("confidence_metrics",),
}
FINAL_SETS = {  # --bounds final: candidate confidence sets per suite (confidence_metrics folders)
    "mountaincar": ("confidence_metrics_pooled_C_12B_peeling",),
    "cartpole": ("confidence_metrics_pooled_C_12B_peeling",),
    "acrobot": ("confidence_metrics_peeling",),
}
OWN_DATA_SETS = ("confidence_metrics", "confidence_metrics_peeling")  # the run's own data: its certificates count too
FINAL_SETS_1B = {  # the figure of 2026-12-17: the tightest of the 1B sets per entry (joint 0.88)
    "mountaincar": ("confidence_metrics", "confidence_metrics_tau1", "confidence_metrics_tau0.1",
                    "confidence_metrics_tau0.01"),
    "cartpole": ("confidence_metrics", "confidence_metrics_tau1", "confidence_metrics_tau0.1",
                 "confidence_metrics_tau0.01"),
}
SET_LABELS = {"confidence_metrics": "the run's own data: 1B transitions at temperature 64 (collected after training on "
                                    "the task, used for its certificate)",
              "confidence_metrics_tau1": "fresh 1B transitions at temperature 1 (actor saved after the task)",
              "confidence_metrics_tau0.1": "fresh 1B transitions at temperature 0.1 (actor saved after the task)",
              "confidence_metrics_tau0.01": "fresh 1B transitions at temperature 0.01 (actor saved after the task)",
              "confidence_metrics_peeling": "the run's own data: 1B transitions at temperature 64 by the actor saved "
                                            "after the task (its certificate's data); time-uniform count bound",
              "confidence_metrics_pooled_C_12B_peeling": "12B transitions at temperature 0.1 by the actor saved after "
                                                         "the task (three independent 4B collections, pooled); "
                                                         "time-uniform count bound"}
UNKNOWN_MDP_RUNS = {  # certified without the true MDP (1B transitions per task at temperature 64)
    "mountaincar": D.ARTIFACTS / "voloshin_mountaincar_continual_sac/sac_certified_rho0.9_taskid_confidence_1b_tau64_1m_20261216",
    "cartpole": D.ARTIFACTS / "discrete_continual_sac/cartpole_certified0.9_te0.5_confidence_1b_tau64_1m_20261216",
    "acrobot": D.ARTIFACTS / "discrete_continual_ppo/acrobot_ppo_certified_confidence_1b_tau64_20261216",
}


def frozenlake(run_name: str = FL_RUN, policy: str = "greedy"):
    """Scaled R[k, i] and bound matrices (unknown, known) per seed of a FrozenLake 5x5 certified run; NaN above the
    diagonal."""
    u = np.array(next(iter({tuple(r.metadata["optimal_returns"])
                            for r in loaders.load_frozenlake_runs(D.FROZENLAKE / "crl_finetune")})))
    out = []
    for run in loaders.load_frozenlake_runs(D.FROZENLAKE / run_name, policy=policy):
        result = json.loads((D.FROZENLAKE / run_name / f"seed_{run.seed}" / "result.json").read_text())
        R = np.asarray(run.returns, float)
        K = len(R)
        Lu, Lk = np.full((K, K), np.nan), np.full((K, K), np.nan)
        for k, task in enumerate(result["tasks"]):
            for c in task["region_certificates"]:
                Lu[k, c["task"] - 1], Lk[k, c["task"] - 1] = c["confidence_set_value"], c["true_model_value"]
        tri = np.tril(np.ones((K, K), bool))
        Lu[tri & np.isnan(Lu)], Lk[tri & np.isnan(Lk)] = 0.0, 0.0  # a task left uncertified: the trivial bound b = 0
        assert np.all(R[~np.isnan(Lk)] >= Lk[~np.isnan(Lk)] - 1e-9) and np.all(Lk[~np.isnan(Lk)] >= Lu[~np.isnan(Lu)] - 1e-9)
        out.append((R / u, Lu / u, Lk / u))
    return out


def control(sequence: str, transitions: int, data: str):
    b, u = np.array(D.control_anchors()[sequence]["baseline"]), np.array(D.control_anchors()[sequence]["optimum"])
    folder = CB if data == "old" else CB / "full_episodes"
    out = []
    runs = {r.seed: r for r in loaders.load_discrete_control_runs(METRICS / "runs" / CONTROL_RUNS[sequence] / "Certified-0.9",
                                                                   policy="greedy")}
    for seed in SEEDS:
        R = np.asarray(runs[seed].returns, float)
        K = len(R)
        rows = [r for r in csv.DictReader((folder / f"{sequence}_seed{seed}.csv").open())
                if int(r["transitions"]) == transitions and r["gamma"] == "1.0"]
        assert len(rows) == K, (sequence, seed, transitions, data)
        lu = {int(r["task_index"]): float(r["bound_confidence"]) for r in rows}
        lk = {int(r["task_index"]): float(r["bound_known"]) for r in rows}
        Lu, Lk = np.full((K, K), np.nan), np.full((K, K), np.nan)
        for i in range(K):  # task i's region holds every later actor
            Lu[i:, i], Lk[i:, i] = lu[i], lk[i]
        tri = ~np.isnan(Lk)
        assert np.all(R[tri] >= Lk[tri] - 1e-6) and np.all(Lk[tri] >= Lu[tri] - 1e-6), (sequence, seed)
        scale = lambda M: (M - b) / (u - b)
        out.append((scale(R), scale(Lu), scale(Lk)))
    return out


def control_unknown_mdp(sequence: str):
    """(R, Lu, Lk, Pu, Pk) per seed of a control-suite run certified on confidence sets: scaled returns, bounds under
    the unknown (confidence sets) and known (exact) MDP, and upper bounds on every task's peak (unknown, known)."""
    b, u = np.array(D.control_anchors()[sequence]["baseline"]), np.array(D.control_anchors()[sequence]["optimum"])
    scale = lambda M: (M - b) / (u - b)
    run_dir = UNKNOWN_MDP_RUNS[sequence]
    out = []
    for run in loaders.load_discrete_control_runs(run_dir, policy="greedy"):
        R = np.asarray(run.returns, float)
        K = len(R)
        sets = [list(csv.DictReader((run_dir / f / f"seed_{run.seed}.csv").open())) for f in METRIC_SETS[sequence]]

        def get(kind, i, best=max):  # the tightest over the sets: largest lower bound, smallest upper bound
            per_set = [[float(r["bound"]) for r in rows if r["kind"] == kind and int(r["task_index"]) == i]
                       for rows in sets]
            return [best(v) for v in zip(*per_set)]

        stages = json.loads((run_dir / f"seed_{run.seed}" / "certificates.json").read_text())
        Lu, Lk = np.full((K, K), np.nan), np.full((K, K), np.nan)
        for i in range(K - 1):  # task i's region holds every later actor
            Lu[i:, i] = get("region_lower", i)[0]
            own = next(st for st in stages if st["after_task"] == run.task_names[i])["region_certificates"]
            Lk[i:, i] = next(c["exact_model_value"] for c in own if c["task"] == run.task_names[i])
        Lu[K - 1, K - 1], Lk[K - 1, K - 1] = get("final_lower", K - 1)[0], R[K - 1, K - 1]  # the final actor itself
        Pu = np.array([max(get("stage_upper", i, best=min)) for i in range(K - 1)])
        Pk = np.array([R[i:, i].max() for i in range(K - 1)])
        tri = ~np.isnan(Lk)
        assert np.all(R[tri] >= Lk[tri] - 1e-6) and np.all(Lk[tri] >= Lu[tri] - 1e-6) and np.all(Pu >= Pk - 1e-6), \
            (sequence, run.seed)
        out.append((scale(R), scale(Lu), scale(Lk), (Pu - b[:K - 1]) / (u - b)[:K - 1], (Pk - b[:K - 1]) / (u - b)[:K - 1]))
    return out


def control_final(sequence: str):
    """--bounds final: (seeds, sources) for a control-suite run certified on confidence sets. Per seed (R, L, Lk, Pu, Pk):
    L[k, i] the tightest certified lower bound on the stage-k actor's return on task i (final row: the final actor's
    point bound; earlier rows: the region after task i, or on the diagonal the actor's own certificate), Lk the same
    policies' certificates on the exact model (point boxes: the final actor's robust value on the exact model, the
    earlier actors' exact greedy returns), Pu the tightest peak upper bound, Pk the exact peak. Each entry's set is chosen by its mean over seeds (FINAL_SETS);
    sources maps "L k i" / "P i" to the chosen folder."""
    b, u = np.array(D.control_anchors()[sequence]["baseline"]), np.array(D.control_anchors()[sequence]["optimum"])
    scale = lambda M: (M - b) / (u - b)
    run_dir, sets = UNKNOWN_MDP_RUNS[sequence], FINAL_SETS[sequence]
    runs = loaders.load_discrete_control_runs(run_dir, policy="greedy")
    K = len(runs[0].returns)
    cand = {f: [] for f in sets}  # per set, per seed: (L, Pu), scaled
    final_exact = []  # per seed: the final actor's point-box value on the exact model, per task
    for run in runs:
        stages = json.loads((run_dir / f"seed_{run.seed}" / "certificates.json").read_text())
        own = {i: next(st["certificate"]["own_certified_lower"] for st in stages
                       if st.get("certificate") and st["after_task"] == run.task_names[i]) for i in range(K - 1)}
        rows = list(csv.DictReader((run_dir / sets[0] / f"seed_{run.seed}.csv").open()))
        final_exact.append([float(next(r["exact"] for r in rows if r["kind"] == "final_lower"
                                       and int(r["task_index"]) == i)) for i in range(K)])
        for f in sets:
            rows = list(csv.DictReader((run_dir / f / f"seed_{run.seed}.csv").open()))
            get = lambda kind, i: [float(r["bound"]) for r in rows if r["kind"] == kind and int(r["task_index"]) == i]
            L = np.full((K, K), np.nan)
            for i in range(K - 1):
                L[i:K - 1, i] = get("region_lower", i)[0]  # the region after task i holds every later actor
                if f in OWN_DATA_SETS:  # the actor's own certificate (the run's data for task i; the time-uniform
                    # set lies inside the union-bound one, so both hold on the same event)
                    L[i, i] = max(L[i, i], own[i])
            L[K - 1] = [get("final_lower", i)[0] for i in range(K)]  # the final actor itself
            Pu = np.array([max(get("stage_upper", i)) for i in range(K - 1)])
            cand[f].append((scale(L), (Pu - b[:K - 1]) / (u - b)[:K - 1]))
    mean_L = {f: np.mean([L for L, _ in cand[f]], axis=0) for f in sets}
    mean_P = {f: np.mean([P for _, P in cand[f]], axis=0) for f in sets}
    sources = {}
    for k in range(K):
        for i in range(k + 1):
            sources[f"L {k} {i}"] = max(sets, key=lambda f: mean_L[f][k, i])
    for i in range(K - 1):
        sources[f"P {i}"] = min(sets, key=lambda f: mean_P[f][i])
    seeds = []
    for n, run in enumerate(runs):
        R = scale(np.asarray(run.returns, float))
        L = np.full((K, K), np.nan)
        for k in range(K):
            for i in range(k + 1):
                L[k, i] = cand[sources[f"L {k} {i}"]][n][0][k, i]
        Pu = np.array([cand[sources[f"P {i}"]][n][1][i] for i in range(K - 1)])
        Pk = np.array([R[i:, i].max() for i in range(K - 1)])
        Lk = np.where(np.isnan(L), np.nan, R)
        Lk[K - 1] = scale(np.asarray(final_exact[n]))
        tri = ~np.isnan(L)
        assert np.all(R[tri] >= Lk[tri] - 1e-6) and np.all(Lk[tri] >= L[tri] - 1e-6) and np.all(Pu >= Pk - 1e-6), \
            (sequence, run.seed)
        seeds.append((R, L, Lk, Pu, Pk))
    return seeds, sources


def frozenlake_final(run_name: str = FL_RUN):
    """--bounds final for FrozenLake: the run's regions per stage, the actors' own certificates on the diagonal and
    the final actor's point bound (final_policy_bounds.csv) in the last row, all under the run's training-data sets;
    no peak upper bounds (peaks capped at the optimum, 1). Known MDP: the actors' exact greedy returns."""
    u = np.array(next(iter({tuple(r.metadata["optimal_returns"])
                            for r in loaders.load_frozenlake_runs(D.FROZENLAKE / "crl_finetune")})))
    final = list(csv.DictReader((D.FROZENLAKE / run_name / "final_policy_bounds.csv").open()))
    seeds = []
    for (R, Lu, _), run in zip(frozenlake(run_name), loaders.load_frozenlake_runs(D.FROZENLAKE / run_name)):
        result = json.loads((D.FROZENLAKE / run_name / f"seed_{run.seed}" / "result.json").read_text())
        K = len(R)
        L = Lu.copy()
        for j, task in enumerate(result["tasks"]):
            L[j, j] = max(L[j, j], task["confidence_lower_value_at_theta"] / u[j])
        L[K - 1] = [float(r["final_policy_lower_bound"]) for r in final if int(r["seed"]) == run.seed] / u
        tri = ~np.isnan(L)
        assert np.all(R[tri] >= L[tri] - 1e-9), run.seed
        seeds.append((R, L, np.where(np.isnan(L), np.nan, R), np.ones(K - 1),
                      np.array([R[i:, i].max() for i in range(K - 1)])))
    return seeds


def aip(M: np.ndarray) -> float:
    return float(np.mean([np.mean(M[k, :k + 1]) for k in range(len(M))]))


def summarise(seeds) -> list[dict]:
    """Per bar: mean ± s.e. of the achieved value and the means of the two bounds (clipped at 0 per seed). A seed is
    (R, Lu, Lk) or (R, Lu, Lk, Pu, Pk) with upper bounds on the peak of every task but the last (unknown, known MDP);
    without them the AF bounds cap every peak at the optimum (1)."""
    K = len(seeds[0][0])
    items = []
    clip = lambda M: np.where(np.isnan(M), np.nan, np.maximum(M, 0.0))
    per = {f"$T_{i + 1}$": [] for i in range(K)} | {"AP": [], "AIP": [], "AF": []}
    for R, Lu, Lk, *peaks in seeds:
        Pu, Pk = peaks if peaks else (np.ones(K - 1), np.ones(K - 1))
        Lu, Lk = clip(Lu), clip(Lk)
        for i in range(K):
            per[f"$T_{i + 1}$"].append((R[K - 1, i], Lu[K - 1, i], Lk[K - 1, i]))
        per["AP"].append((R[K - 1].mean(), Lu[K - 1].mean(), Lk[K - 1].mean()))
        per["AIP"].append((aip(R), aip(Lu), aip(Lk)))
        per["AF"].append((average_forgetting(R), np.mean(Pu - Lu[K - 1, :K - 1]), np.mean(Pk - Lk[K - 1, :K - 1])))
    for label, vals in per.items():
        v = np.array(vals)
        items.append({"label": label, "value": v[:, 0].mean(), "se": v[:, 0].std(ddof=1) / np.sqrt(len(v)),
                      "unknown": v[:, 1].mean(), "known": v[:, 2].mean(), "upper": label == "AF"})
    return items


# Per layout: figure size (in), font sizes (pt), mark sizes (pt). The column version (default) is a 2 x 2 grid at
# \columnwidth with 6-7 pt text, the AAAI minimum being 6 pt; the text version is one row at \textwidth (figure*).
LAYOUTS = {
    "column": {"size": (D.COLUMN_WIDTH, 2.75), "grid": [[0, 1], [2, 3]], "title": 7, "label": 7, "tick": 6,
               "legend": 6.5, "value": D.MIN_FONT, "bound_lw": 1.1, "ring_lw": 1.8, "err_lw": 0.5},
    "text": {"size": (D.TEXT_WIDTH, 1.95), "grid": [[0, 1, 2, 3]], "title": 8, "label": 8, "tick": 7,
             "legend": 7, "value": D.MIN_FONT, "bound_lw": 1.4, "ring_lw": 2.2, "err_lw": 0.6},
}
GAP = 0.6  # extra space between the task bars and the AP / AIP / AF bars, in bar slots


def draw_panel(ax, title: str, items: list[dict], st: dict, top: float = 1.0, show_known: bool = True) -> None:
    bar_w, mark_w = 0.62, 0.8
    ring = [pe.Stroke(linewidth=st["ring_lw"], foreground="white"), pe.Normal()]
    n_tasks = len(items) - 3
    x = np.r_[np.arange(n_tasks), n_tasks + GAP + np.arange(3)]
    ax.axvline(n_tasks - 0.5 + GAP / 2, color=D.GRID, lw=0.5, zorder=0)
    ax.yaxis.grid(True, color=D.GRID, lw=0.4, zorder=0)
    ax.set_axisbelow(True)
    for xi, it in zip(x, items):
        ax.bar(xi, it["value"], width=bar_w, color=OURS, zorder=2)
        ax.errorbar(xi, it["value"], yerr=it["se"], color=D.MUTED, lw=st["err_lw"], capsize=0, zorder=3)
        for key, colour, z in ((("known", KNOWN, 4),) if show_known else ()) + (("unknown", UNKNOWN, 5),):
            ax.plot([xi - mark_w / 2, xi + mark_w / 2], [it[key]] * 2, color=colour, lw=st["bound_lw"],
                    solid_capstyle="butt", path_effects=ring, zorder=z, clip_on=False)
        if it["upper"]:  # AF is about 0: the bar is invisible, so its value is labelled
            y = it["value"] + it["se"] + 0.02
            for m in sorted((it["known"], it["unknown"]) if show_known else (it["unknown"],)):  # clear a marker
                if y - 0.02 < m < y + 0.08:
                    y = m + 0.03
            ax.text(xi, y, f"{it['value']:.2f}", ha="center", va="bottom", fontsize=st["value"], color=D.MUTED,
                    zorder=6)
    ax.set_xticks(x, [it["label"] for it in items])
    ax.tick_params(axis="x", length=0, labelsize=st["tick"])
    ax.tick_params(axis="y", labelsize=st["tick"])
    ax.set_xlim(x[0] - 0.6, x[-1] + 0.6)
    ax.set_ylim(0, top)  # above 1 only when a bound is (an AF upper bound above 1 is vacuous)
    ax.set_yticks([0, 0.25, 0.5, 0.75, 1.0], ["0", "0.25", "0.5", "0.75", "1"])
    ax.set_title(title, fontsize=st["title"])


def draw(panels, path: Path, layout: str = "column", show_known: bool = True) -> None:
    plt.rcParams.update(D.RC_PARAMS)
    st = LAYOUTS[layout]
    fig = plt.figure(figsize=st["size"], layout="constrained")
    fig.get_layout_engine().set(w_pad=0.035, h_pad=0.03, wspace=0.03, hspace=0.04)
    rows = fig.add_gridspec(len(st["grid"]), 1)
    highest = max(max(it["known"] if show_known else 0.0, it["unknown"]) for _, items in panels for it in items)
    top = 1.0 if highest <= 1.0 else float(np.ceil((highest + 0.03) * 10) / 10)
    for r, row in enumerate(st["grid"]):  # each row gets its own widths, proportional to its bar slots
        widths = [len(panels[p][1]) + GAP for p in row]
        cells = rows[r].subgridspec(1, len(row), width_ratios=widths)
        for c, p in enumerate(row):
            ax = fig.add_subplot(cells[c])
            draw_panel(ax, *panels[p], st, top, show_known)
            if c == 0:
                ax.set_ylabel("Scaled return", fontsize=st["label"])
            else:
                ax.tick_params(axis="y", labelleft=False)
    handles = [Patch(color=OURS, label="Achieved"),
               Line2D([], [], color=UNKNOWN, lw=st["bound_lw"], label="Bound, unknown MDP")]
    if show_known:
        handles.append(Line2D([], [], color=KNOWN, lw=st["bound_lw"], label="Bound, known MDP"))
    title = ("Certified lower bounds (upper bounds for AF)" if show_known else
             "Certified bounds on the policies (lower; upper for AF)")
    fig.legend(handles=handles, loc="outside upper center", ncol=len(handles), handlelength=1.3, columnspacing=1.2,
               fontsize=st["legend"], title=title, title_fontsize=st["legend"])
    fig.savefig(path.with_suffix(".pdf"))
    fig.savefig(path.with_suffix(".png"))
    plt.close(fig)


def write_settings(sources: dict, path: Path) -> None:
    """The data behind every --bounds final entry, per suite."""
    names = {s: D.control_anchors()[s]["tasks"] for s in ("mountaincar", "cartpole", "acrobot")}
    lines = ["# Certified bounds of certified_guarantees_bars: data behind each bound", "",
             "Final policy = the actor after the last task. One confidence set per task for every suite, so the bounds "
             "hold jointly with probability >= 0.97 (FrozenLake, 5 tasks: >= 0.95). Every set: delta 0.01 per task "
             "(0.008 transitions, 0.001 reward, 0.001 start distribution; FrozenLake: its own confidence model), "
             "32,000 parallel rollout streams for the rollout data.", "",
             "## FrozenLake 5x5", "",
             "Every task: the run's PPO training transitions for that task (its certificate's data). No upper bounds on "
             "the peaks: the AF bound caps them at the optimum.", ""]
    for suite in ("acrobot", "mountaincar", "cartpole"):
        src = sources[suite]
        K = len(names[suite])
        lines += [f"## {suite.capitalize() if suite != 'mountaincar' else 'MountainCar'}"
                  .replace("Cartpole", "CartPole"), "",
                  "| Bound | Data |", "|---|---|"]
        lines += [f"| final policy on {names[suite][i]} (T{i + 1}, AP) | {SET_LABELS[src[f'L {K - 1} {i}']]} |"
                  for i in range(K)]
        lines += [f"| peak upper bound on {names[suite][i]} (AF) | {SET_LABELS[src[f'P {i}']]} |" for i in range(K - 1)]
        earlier = sorted({SET_LABELS[v] for key, v in src.items() if key.startswith("L") and int(key.split()[1]) < K - 1})
        lines += [f"| earlier stages' actors (AIP) | {'; '.join(earlier)} |", ""]
    path.write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--control", choices=("runs", "posthoc"), default="runs",
                        help="runs: the control suites' runs certified without the true MDP (default); posthoc: the "
                             "exact-model runs' regions re-certified on confidence sets (the figure before 2026-12-17)")
    parser.add_argument("--transitions", type=int, default=64_000_000,
                        help="posthoc: data per task behind the control suites' unknown-MDP bounds")
    parser.add_argument("--layout", choices=tuple(LAYOUTS), default="column",
                        help="column: 2 x 2 at the AAAI column width (default); text: one row at the text width")
    parser.add_argument("--data", choices=("old", "new"), default="old",
                        help="old: confidence_bounds/ (1M-64M); new: full_episodes/ (whole-episode data, 1M/4M)")
    parser.add_argument("--bounds", choices=("final", "regions"), default="final",
                        help="final: guarantees on the final policy (and each stage's actor for AIP; default); "
                             "regions: on the certified regions")
    args = parser.parse_args()
    final_mode = args.bounds == "final" and args.control == "runs"
    panels, table, sources = [], [], {}
    for sequence, title in SUITES:
        if final_mode:
            if sequence == "frozenlake":
                seeds = frozenlake_final()
                sources[sequence] = None
            else:
                seeds, sources[sequence] = control_final(sequence)
        elif sequence == "frozenlake":
            seeds = frozenlake()
            if args.control == "runs":  # no unknown-MDP peak bounds: the optimum; known MDP: the exact peaks
                seeds = [(R, Lu, Lk, np.ones(len(R) - 1), np.array([R[i:, i].max() for i in range(len(R) - 1)]))
                         for R, Lu, Lk in seeds]
        elif args.control == "runs":
            seeds = control_unknown_mdp(sequence)
        else:
            seeds = control(sequence, args.transitions, args.data)
        items = summarise(seeds)
        panels.append((title, items))
        table += [{"sequence": sequence, "item": it["label"].replace("$", "").replace("_", ""),
                   "achieved_mean": it["value"], "achieved_se": it["se"],
                   "bound_unknown_mdp": it["unknown"], "bound_known_mdp": it["known"],
                   "bound_kind": "upper" if it["upper"] else "lower"} for it in items]
    if final_mode:
        tag = ""
    elif args.control == "runs":
        tag = "_regions"
    else:
        tag = "_posthoc64M" if (args.transitions, args.data) == (64_000_000, "old") else \
            f"_posthoc_{args.transitions // 10**6}M_{args.data}"
    tag += "" if args.layout == "column" else "_textwidth"
    path = D.OUT / f"certified_guarantees_bars{tag}"
    draw(panels, path, args.layout)
    if final_mode:
        write_settings(sources, D.OUT / "certified_guarantees_bars_settings.md")
    with path.with_suffix(".csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(table[0]))
        writer.writeheader()
        writer.writerows(table)
    for row in table:
        known = "" if row["bound_known_mdp"] is None else f"  known {row['bound_known_mdp']:.3f}"
        print(f"{row['sequence']:12s} {row['item']:4s} achieved {row['achieved_mean']:.3f} ± {row['achieved_se']:.3f}  "
              f"unknown {row['bound_unknown_mdp']:.3f}{known} ({row['bound_kind']})")
    print("Saved", path.with_suffix(".pdf"))


if __name__ == "__main__":
    main()
