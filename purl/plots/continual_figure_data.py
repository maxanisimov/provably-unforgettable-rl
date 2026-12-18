#!/usr/bin/env python3
"""Stage-by-task returns and certified lower bounds of every continual method on four discrete-state sequences.

    python continual_figure_data.py --sequence {frozenlake,mountaincar,cartpole,acrobot} [--out <dir>]

Writes ``<out>/stage_returns_<sequence>.csv``, one row per (method, seed, stage j, task i <= j): the exact expected
discounted return of the greedy policy saved after training on task j, evaluated on task i, and for certified
retention (ours) the certified lower bound on that return. The figure scripts read these files.

- FrozenLake 5x5 (5 tasks, PPO): ``returns[i][j]`` (``returns_greedy`` for the baselines) and ``guaranteed[i]`` from
  each seed's result.json; gamma 0.98, T 50. The bound holds for every j >= i, jointly over the tasks with
  probability 0.95 (confidence sets of the unknown transition model).
- MountainCar (SAC), CartPole (SAC), Acrobot (PPO), 3 tasks each, known models: returns recomputed from the saved
  actors on the exact model, gamma 0.99, 200 steps. The bound on task i < K is the robust discounted value over
  ``region_after_<task i>.pt``, the region certified right after task i: the actor is clamped into a subset of it
  at every later stage, so one bound per task covers every j >= i. The last task gets no region, and its bound is
  the final actor's own (point-box) certificate, which equals its return.

Methods without runs on a sequence are simply absent from its CSV; the figures draw placeholders for them. Checks
(on failure the script raises): the recomputed undiscounted greedy returns match the logged stages.json, the
undiscounted robust value of each region matches certificates.json, no actor is NaN, and bound <= return
everywhere.
"""

from __future__ import annotations

import argparse
import csv
from functools import lru_cache
import json
import math
import os
import sys
import time
from pathlib import Path

for variable in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ[variable] = "1"
REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
from purl import paths  # noqa: E402

import numpy as np  # noqa: E402
import torch  # noqa: E402

@lru_cache(maxsize=1)
def control_anchors() -> dict:
    """Load normalization data only when a figure needs the historical study."""
    path = ARTIFACTS / "control_crl_metrics_20261112/anchors.json"
    if not path.is_file():
        raise FileNotFoundError(f"Missing {path}. Set PURL_LEGACY_ROOT to the checkout containing the saved runs.")
    return json.loads(path.read_text())


ARTIFACTS = paths.CONTROL
OUT = ARTIFACTS / "continual_figures_20261110"
FROZENLAKE = paths.FROZENLAKE / "runs/slippery_5x5_sequence"
SEEDS = range(10)  # explicit: MountainCar keeps crashed attempts as seed_N_crashed_20261106
METHODS = ("ours", "finetune", "ewc", "lwf", "clear", "gem", "agem")
# sequence -> method -> run directory (methods not run on a sequence are left out)
RUNS = {
    "frozenlake": {
        "ours": FROZENLAKE / "certified",
        "finetune": FROZENLAKE / "crl_finetune",
        "ewc": FROZENLAKE / "crl_ewc",
        "lwf": FROZENLAKE / "crl_lwf",
        "clear": FROZENLAKE / "crl_clear",
        "gem": FROZENLAKE / "crl_gem",
        "agem": FROZENLAKE / "crl_agem",
    },
    "mountaincar": {m: ARTIFACTS / "voloshin_mountaincar_continual_sac" / d for m, d in {
        "ours": "sac_certified_rho0.9_taskid_1m_20261106",
        "finetune": "sac_taskid_1m_20261105",
        "lwf": "sac_lwf_lambda100_taskid_1m_20261106",
        "clear": "sac_clear_taskid_1m_20261106",
    }.items()},
    "cartpole": {m: ARTIFACTS / "discrete_continual_sac" / f"cartpole_{d}_te0.5_1m_20261108" for m, d in {
        "ours": "certified0.9", "finetune": "plain", "lwf": "lwf100", "clear": "clear"}.items()},
    "acrobot": {m: ARTIFACTS / "discrete_continual_ppo" / f"acrobot_ppo_{d}_1m_20261109" for m, d in {
        "ours": "certified", "finetune": "plain", "lwf": "lwf100", "clear": "clear", "gem": "gem",
        "agem": "agem"}.items()},
}
GAMMA = {"frozenlake": 0.98, "mountaincar": 0.99, "cartpole": 0.99, "acrobot": 0.99}
FIELDS = ["sequence", "method", "seed", "stage", "after_task", "task_index", "task", "return", "bound"]

# Figure style shared by plot_continual_forgetting.py and plot_continual_final_performance.py.
# Method colours (user choice 2026-11-10, extending the 2026-11-09 continual-learning set): dataviz reference slots in
# this draw order pass the palette validator (adjacent CVD dE >= 9.1, normal vision >= 19.6); aqua, yellow and magenta
# are below 3:1 on white, so every baseline is also hatched.
SEQUENCE_LABELS = {"frozenlake": ("FrozenLake 5×5", "PPO"), "mountaincar": ("MountainCar", "SAC"),
                   "cartpole": ("CartPole", "SAC"), "acrobot": ("Acrobot", "PPO")}
METHOD_LABELS = {"ours": "Certified retention (ours)", "finetune": "Fine-tuning", "ewc": "EWC", "lwf": "LwF",
                 "clear": "CLEAR", "gem": "GEM", "agem": "A-GEM"}
METHOD_COLORS = {"ours": "#2a78d6", "finetune": "#eb6834", "ewc": "#1baf7a", "lwf": "#eda100", "clear": "#e87ba4",
                 "gem": "#008300", "agem": "#4a3aa7"}
METHOD_HATCHES = {"ours": None, "finetune": "////", "ewc": "\\\\\\\\", "lwf": "....", "clear": "xxxx", "gem": "----",
                  "agem": "||||"}
INK, MUTED, GRID, PLACEHOLDER = "#0b0b0b", "#52514e", "#d9d8d3", "#f1f0ed"
# AAAI two-column format (aaai2x.sty): \textwidth 7.0 in, \columnsep 0.375 in, so \columnwidth 3.3125 in. Figures
# are saved at exactly these widths (no bbox_inches="tight"), so \includegraphics needs no scaling and the font sizes
# below are the printed sizes: 8 pt labels, 7 pt ticks and legends, 6 pt minimum. STIX is a Times clone, matching
# the AAAI body font; TrueType embedding (fonttype 42) avoids the Type 3 fonts the AAAI checker rejects.
TEXT_WIDTH, COLUMN_WIDTH = 7.0, 3.3125
MIN_FONT = 6
RC_PARAMS = {
    "font.family": "STIXGeneral", "mathtext.fontset": "stix", "font.size": 8, "axes.labelsize": 8,
    "axes.titlesize": 8, "xtick.labelsize": 7, "ytick.labelsize": 7, "legend.fontsize": 7, "axes.linewidth": 0.6,
    "xtick.major.width": 0.6, "ytick.major.width": 0.6, "xtick.major.size": 2.5, "ytick.major.size": 2.5,
    "axes.spines.top": False, "axes.spines.right": False, "legend.frameon": False, "pdf.fonttype": 42,
    "ps.fonttype": 42, "savefig.dpi": 600, "hatch.linewidth": 0.5, "legend.handletextpad": 0.4,
    "legend.borderaxespad": 0.2, "xtick.major.pad": 1.5, "ytick.major.pad": 1.5, "axes.titlepad": 3,
}


BOUND_SOURCES = ("known", "confidence")
CONFIDENCE_TRANSITIONS = 1_000_000  # the confidence-set bounds the figures use: about each task's training budget
# Worst possible discounted return over the 200 (FrozenLake: 50) steps: every step at the largest cost (CartPole's
# failure state costs 2). A certified bound at this value carries no information.
WORST_RETURN = {"frozenlake": 0.0, "mountaincar": -(1 - 0.99 ** 200) / 0.01,
                "cartpole": -2 * (1 - 0.99 ** 200) / 0.01, "acrobot": -(1 - 0.99 ** 200) / 0.01}


def load_rows(sequence: str, out: Path = OUT, bounds: str = "known") -> list[dict]:
    """The rows of stage_returns_<sequence>.csv, with numeric fields converted.

    bounds="known" keeps each row's bound: FrozenLake's guarantee (confidence sets from the PPO training transitions,
    about 1M per task) and, for the other sequences, the robust value over the certified region on the exact model.
    bounds="confidence" replaces the latter by the robust value over the same region and over a confidence set from
    CONFIDENCE_TRANSITIONS transitions (continual_confidence_bounds.py, confidence_bounds.csv, gamma 0.99); FrozenLake's
    bounds already are confidence-set bounds from its training data and are kept."""
    if bounds not in BOUND_SOURCES:
        raise ValueError(f"bounds must be one of {BOUND_SOURCES}")
    with (out / f"stage_returns_{sequence}.csv").open() as handle:
        rows = list(csv.DictReader(handle))
    for r in rows:
        for key in ("seed", "stage", "task_index"):
            r[key] = int(r[key])
        for key in ("return", "bound"):
            r[key] = float(r[key])
    if bounds == "confidence" and sequence != "frozenlake":
        with (out / "confidence_bounds.csv").open() as handle:
            table = {(int(c["seed"]), int(c["task_index"])): float(c["bound_confidence"])
                     for c in csv.DictReader(handle)
                     if c["sequence"] == sequence and int(c["transitions"]) == CONFIDENCE_TRANSITIONS
                     and abs(float(c["gamma"]) - GAMMA[sequence]) < 1e-12}
        for r in rows:
            if r["method"] == "ours":
                r["bound"] = table[(r["seed"], r["task_index"])]
                assert r["bound"] <= r["return"] + 1e-9, (sequence, r)
    return rows


# ---------------------------------------------------------------------------
# FrozenLake: everything is in result.json
# ---------------------------------------------------------------------------
def frozenlake_rows() -> list[dict]:
    rows = []
    for method, run in RUNS["frozenlake"].items():
        for seed in SEEDS:
            r = json.loads((run / f"seed_{seed}" / "result.json").read_text())
            assert r["seed"] == seed and r.get("policy", "greedy") == "greedy", (run, seed)
            R = np.array(r["returns"] if method == "ours" else r["returns_greedy"])
            G = r["guaranteed"]
            K = len(R)
            for j in range(K):
                for i in range(j + 1):
                    bound = G[i] if method == "ours" else math.nan
                    if method == "ours":
                        assert R[i, j] >= bound, (seed, i, j)
                    rows.append({"sequence": "frozenlake", "method": method, "seed": seed, "stage": j,
                                 "after_task": f"task{j + 1}", "task_index": i, "task": f"task{i + 1}",
                                 "return": float(R[i, j]), "bound": bound})
    return rows


# ---------------------------------------------------------------------------
# Known-model sequences: recompute from the saved actors
# ---------------------------------------------------------------------------
def discounted_return(m, probs_live: torch.Tensor, gamma: float) -> float:
    probs = torch.zeros(m.n_states, m.n_actions, dtype=torch.float64)
    probs[m.live] = probs_live
    V = torch.zeros(m.n_states, dtype=torch.float64)
    for _ in range(m.horizon):
        Q = m.reward + gamma * (m.P @ V).reshape(m.n_states, m.n_actions)
        V = torch.where(m.terminal, 0.0, (probs * Q).sum(-1))
    return float(m.mu @ V)


def robust_return(m, allowed_live: torch.Tensor, gamma: float) -> float:
    """Worst discounted return over every policy that picks an allowed action in each live state."""
    allowed = torch.ones(m.n_states, m.n_actions, dtype=torch.bool)
    allowed[m.live] = allowed_live
    L = torch.zeros(m.n_states, dtype=torch.float64)
    for _ in range(m.horizon):
        Q = m.reward + gamma * (m.P @ L).reshape(m.n_states, m.n_actions)
        L = torch.where(m.terminal, 0.0, torch.where(allowed, Q, math.inf).min(-1).values)
    return float(m.mu @ L)


def load_known_model(sequence: str):
    """(task names, exact models, live-state inputs per task, number of actions)."""
    from purl.experiments import mountaincar_certified_retention as M

    if sequence == "mountaincar":
        from purl.experiments import run_voloshin_mountaincar_continual_rl as mc

        from purl.discrete_state_envs.mountain_car import continual_tasks

        envs = continual_tasks.make_task_sequence(mc.SEQUENCE)
        names = list(mc.TASK_NAMES)
        models = [M.mountain_car_task_model(env, mc.HORIZON) for env in envs]
        feats = [mc.feature_table(env, k, "onehot") for k, env in enumerate(envs)]
    else:
        from purl.experiments import run_discrete_continual_rl as runner

        suite = runner.load_suite(sequence)
        names = [t.name for t in suite.tasks]
        models = [M.ExactTaskModel.from_task_model(suite.model(k)) for k in range(len(names))]
        table = runner.feature_table(suite, "onehot")
        S = suite.n_states
        feats = [table[k * S:(k + 1) * S] for k in range(len(names))]
    xs = [torch.tensor(f).double()[m.live] for f, m in zip(feats, models)]
    return names, models, xs, models[0].n_actions


def known_model_rows(sequence: str) -> list[dict]:
    from purl.experiments import mountaincar_certified_retention as M

    start = time.time()
    names, models, xs, A = load_known_model(sequence)
    print(f"{sequence}: exact models built in {time.time() - start:.0f} s", flush=True)
    K, gamma = len(names), GAMMA[sequence]
    d_in = xs[0].shape[1]
    rows = []
    for method, run in RUNS[sequence].items():
        for seed in SEEDS:
            d = run / f"seed_{seed}"
            assert (d / "done").exists(), d
            logged = json.loads((d / "stages.json").read_text())
            bounds = [math.nan] * K
            if method == "ours":
                certificates = json.loads((d / "certificates.json").read_text())
                for i in range(K - 1):
                    region = torch.load(d / f"region_after_{names[i]}.pt")
                    lo, hi = ([t.double() for t in region[key]] for key in ("lower", "upper"))
                    allowed = M.greedy_allowed(lo, hi, xs[i])
                    bounds[i] = robust_return(models[i], allowed, gamma)
                    # the undiscounted robust value must be the region certificate logged after task i
                    logged_cert = next(c["certified"] for c in certificates[i]["region_certificates"]
                                       if c["task"] in (i, names[i]))
                    undiscounted = models[i].robust_greedy_value(allowed)
                    assert abs(undiscounted - logged_cert) < 1e-6, (sequence, seed, names[i], undiscounted, logged_cert)
            for j, stage in enumerate(names):
                state = torch.load(d / f"model_after_{stage}.pt")
                actor = torch.nn.Sequential(torch.nn.Linear(d_in, 64), torch.nn.ReLU(), torch.nn.Linear(64, 64),
                                            torch.nn.ReLU(), torch.nn.Linear(64, A))
                actor.load_state_dict(state["actor"])
                if any(torch.isnan(p).any() for p in actor.parameters()):
                    raise RuntimeError(f"{run.name} seed {seed} after {stage}: NaN actor")
                theta = [p.detach().double() for p in actor.parameters()]
                for i in range(j + 1):
                    with torch.no_grad():
                        greedy = torch.nn.functional.one_hot(actor(xs[i].float()).argmax(1), A).double()
                    undiscounted = models[i].policy_return(greedy)
                    logged_return = logged[stage][f"{names[i]}_return_greedy"]
                    assert abs(undiscounted - logged_return) < 1e-4, (sequence, method, seed, stage, names[i],
                                                                      undiscounted, logged_return)
                    ret = discounted_return(models[i], greedy, gamma)
                    bound = bounds[i]
                    if method == "ours" and i == K - 1:  # last task: the final actor's own certificate
                        bound = robust_return(models[i], M.greedy_allowed(theta, theta, xs[i]), gamma)
                    if bound == bound:
                        assert bound <= ret + 1e-9, (sequence, seed, stage, names[i], bound, ret)
                    rows.append({"sequence": sequence, "method": method, "seed": seed, "stage": j,
                                 "after_task": stage, "task_index": i, "task": names[i], "return": ret,
                                 "bound": bound})
        print(f"{sequence}: {method} done ({time.time() - start:.0f} s)", flush=True)
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--sequence", choices=tuple(RUNS), required=True)
    parser.add_argument("--out", type=Path, default=OUT)
    args = parser.parse_args()
    torch.set_num_threads(1)
    rows = frozenlake_rows() if args.sequence == "frozenlake" else known_model_rows(args.sequence)
    args.out.mkdir(parents=True, exist_ok=True)
    path = args.out / f"stage_returns_{args.sequence}.csv"
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=FIELDS)
        writer.writeheader()
        writer.writerows(rows)
    print(f"wrote {path} ({len(rows)} rows)")


if __name__ == "__main__":
    main()
