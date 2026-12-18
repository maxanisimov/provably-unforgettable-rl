"""Data-only PURL on the three-task continuous MountainCar sequence (right_flag -> left_hill -> valley_park).

Every retention box is certified from fresh episodes of the task's own policy only (no dynamics model, no
Lipschitz assumption), with the box-uniform importance-weight lower bound:

    for all theta in Theta:  (J_k(theta) - J_min) (1 - gamma) >= E_{pi_k}[ w_Theta(tau) gamma^T ],
    w_Theta(tau) = prod_t min_{theta' in Theta} pi_theta'(a_t | s_t, e_k) / pi_k(a_t | s_t, e_k)  (IBP),

plus an empirical Bernstein bound (Maurer-Pontil) and a union bound over a scale grid fixed in advance
(delta per task). Every reward is -1 until the goal, so gamma^T in [0, 1] and w_Theta in [0, 1].

NO TASK-SPECIFIC PARAMETERS. The box family treats every actor parameter alike,
    Theta_k(s) = [theta_k - s max(|theta_k|, 1e-3), theta_k + s max(|theta_k|, 1e-3)]  cap  C_{k-1},
including the first-layer weights on every task-ID input: no column is left free, given radius 0, or set
to 0. The task ID is only part of the observation (as the environments provide it). The task-1 model is the
certified run's PPO policy, trained from scratch with SB3's random initialisation (the unused task-ID columns
keep their random initial values).

Per task k: PPO from theta_{k-1} projected onto C_{k-1} (task 1: copied from the certified run of the same
seed; same PPO seeds and shaping potentials as the other methods), then N fresh episodes of pi_k, the bound at
theta_k (J_lb, target L_k = J_min + rho (J_lb - J_min)), and the largest grid box B_k with bound >= L_k
(not needed for the last task). C_k = C_{k-1} cap B_k. Output in the continual_pipeline layout, so
evaluate_continual.py checks J_j(theta_K) >= L_j with the true MDP afterwards.

    python -m purl.bellman_certificate.scripts.data_only_purl --seed 0 --out results/continual_dataonly/seed0
"""

from __future__ import annotations

import argparse
import json
import shutil
import time
from pathlib import Path

from purl import paths

import numpy as np
import torch

from purl.bellman_certificate import mountain_car as mc
from purl.bellman_certificate.cert_task import continual_task
from purl.bellman_certificate.networks import (
    MLP,
    ParamBox,
    policy_prob_bounds,
    policy_probs,
)
from purl.bellman_certificate.rollouts import sample_actions
from purl.bellman_certificate.scripts import continual_pipeline as cp

TASKS = cp.TASKS
G = mc.GAMMA
J_MIN = -1.0 / (1.0 - G)
SCALES = 1e-4 * 2.0 ** (np.arange(41) / 4.0)  # fixed before any data: union bound over 41 scales
MAX_STEPS = 2000


def collect(net_k: MLP, task_name: str, n: int, seed: int):
    """n fresh episodes of pi_k in task k: observed pairs, chosen-action probabilities, gamma^T."""
    task = continual_task(task_name)
    rng = np.random.default_rng(seed)
    x, v = task.start.sample(n, rng)
    active = np.ones(n, bool)
    T = np.full(n, MAX_STEPS)
    S, A, P, EP = [], [], [], []
    for t in range(MAX_STEPS):
        idx = np.flatnonzero(active)
        if idx.size == 0:
            break
        s = np.stack([x[idx], v[idx]], 1)
        p = policy_probs(net_k, s)
        a = sample_actions(p, rng)
        S.append(s), A.append(a), P.append(p[np.arange(idx.size), a].astype(np.float64)), EP.append(idx)
        x2, v2, done = task.step(x[idx], v[idx], a)
        x[idx], v[idx] = x2, v2
        T[idx[done]] = t + 1
        active[idx[done]] = False
    gT = np.where(~active, G ** T, 0.0)  # unfinished after MAX_STEPS: 0 (a lower bound)
    return dict(S=np.concatenate(S), A=np.concatenate(A), P=np.concatenate(P), EP=np.concatenate(EP),
                gT=gT, n=n, success=float((~active).mean()))


def emp_bernstein_lower(y, delta):
    m = y.size
    ln = np.log(2.0 / delta)
    return y.mean() - np.sqrt(2 * y.var(ddof=1) * ln / m) - 7 * ln / (3 * (m - 1))


def uniform_box(net: MLP, s: float, c_lo, c_hi):
    """The same relative radius for EVERY parameter (task-ID columns included), cap C_{k-1}."""
    theta = net.flat_params()
    r = s * np.maximum(np.abs(theta), 1e-3)
    lo = np.maximum(theta - r, c_lo)
    hi = np.minimum(theta + r, c_hi)
    lo = np.nextafter(lo, -np.inf)  # outward rounding of theta -+ r (then capped below)
    hi = np.nextafter(hi, np.inf)
    lo, hi = np.maximum(lo, c_lo), np.minimum(hi, c_hi)
    assert np.all(lo <= theta) and np.all(theta <= hi)
    return lo, hi


def is_bound(net_k: MLP, data, s: float, c_lo, c_hi, delta: float) -> float:
    if s == 0:
        y = data["gT"]
    else:
        lo, hi = uniform_box(net_k, s, c_lo, c_hi)
        nl, nh = net_k.with_flat_params(lo), net_k.with_flat_params(hi)
        pbox = ParamBox(nl.weights, nh.weights, nl.biases, nh.biases)
        pl, _ = policy_prob_bounds(net_k, data["S"], data["S"], pbox=pbox, float32=True)
        plo = pl[np.arange(data["S"].shape[0]), data["A"]]
        logr = np.log(np.maximum(plo, 1e-300)) - np.log(data["P"])
        logw = np.bincount(data["EP"], weights=logr, minlength=data["n"])
        y = np.exp(np.minimum(logw, 0.0)) * data["gT"]
    # every return is >= J_MIN, so clipping the bound there keeps it sound
    return float(max(J_MIN, J_MIN + emp_bernstein_lower(y, delta / len(SCALES)) / (1 - G)))


def largest_box(net_k, data, L, c_lo, c_hi, delta, log):
    rows = []

    def ok(i):
        b = is_bound(net_k, data, float(SCALES[i]), c_lo, c_hi, delta)
        rows.append(dict(scale=float(SCALES[i]), bound=b))
        log(f"    scale {SCALES[i]:.3e}: bound {b:.3f} (L {L:.3f})")
        return b >= L

    lo, hi = -1, len(SCALES)  # invariant: ok(lo) (or the point box), not ok(hi)
    i = 8
    while True:  # exponential search from 4e-4, then bisection on the grid
        if ok(i):
            lo = i
            if i == len(SCALES) - 1:
                break
            i = min(i + 8, len(SCALES) - 1)
        else:
            hi = i
            break
    while hi - lo > 1:
        mid = (lo + hi) // 2
        if ok(mid):
            lo = mid
        else:
            hi = mid
    return (float(SCALES[lo]) if lo >= 0 else 0.0), rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--certified-dir", default=None, help="certified run of this seed (task-1 model, potentials)")
    ap.add_argument("--episodes", type=int, default=20_000)
    ap.add_argument("--rho", type=float, default=0.8)
    ap.add_argument("--delta", type=float, default=0.01, help="per task")
    ap.add_argument("--timesteps", type=int, default=1_000_000)
    ap.add_argument("--ent-coef", type=float, default=0.0, help="PPO entropy bonus from task 2 on")
    args = ap.parse_args()
    torch.set_num_threads(1)
    root = paths.BELLMAN
    cr = Path(args.certified_dir) if args.certified_dir else root / f"continual/certified/seed{args.seed}"
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "config.json").write_text(json.dumps(vars(args), indent=2))
    t0 = time.time()

    def log(msg):
        print(f"[{time.time() - t0:7.0f}s] {msg}", flush=True)

    summary = dict(method="data-only PURL, uniform box over all parameters (no task-specific weights)",
                   stages={})
    c_lo = c_hi = None
    prev_model = None
    for k, task in enumerate(TASKS):
        d = out / f"task{k + 1}_{task}"
        d.mkdir(exist_ok=True)
        stage = {}
        log(f"=== seed {args.seed} task {k + 1} ({task}) ===")
        if k == 0:
            for f in ("ppo_model.zip", "policy_full.npz"):
                shutil.copy(cr / d.name / f, d / f)
            stage["ppo"] = dict(copied_from=str(cr / d.name))
        else:
            pz = np.load(cr / d.name / "potential.npz")
            _, info = cp.train_ppo(task, k, 1000 * args.seed + 10 * k, args.timesteps, cp.SHAPING[task],
                                   (pz["grid"], pz["height"]), prev_model, (c_lo, c_hi), d, None,
                                   args.ent_coef)
            stage["ppo"] = info
            log(f"  PPO-PGD done in {info['train_time_s']:.0f}s (in C_{k}: {info['in_constraint_set']})")
        prev_model = d / "ppo_model.zip"
        net = MLP.load(d / "policy_full.npz")
        net_k = net.for_task(k)
        if c_lo is None:
            c_lo = np.full(net.n_params, -np.inf)
            c_hi = np.full(net.n_params, np.inf)

        # fresh episodes of pi_k for the certificate
        data = collect(net_k, task, args.episodes, seed=10_000_000 + 1000 * args.seed + k)
        J_emp = float(J_MIN + data["gT"].mean() / (1 - G))
        J_lb = is_bound(net_k, data, 0.0, c_lo, c_hi, args.delta)
        L = J_MIN + args.rho * (J_lb - J_MIN)
        stage.update(J_ach=J_lb, L=L, J_emp_data=J_emp, data_success=data["success"],
                     pairs=int(data["S"].shape[0]), episodes=args.episodes)
        log(f"  data: {data['S'].shape[0]} pairs, success {data['success']:.3f}; bound at theta_{k + 1} "
            f"{J_lb:.3f} (empirical {J_emp:.3f}); target L {L:.3f}")

        if k < len(TASKS) - 1:
            if J_lb <= J_MIN + 1e-6:
                log("  trivial bound: nothing to retain, B = whole space")
                s_best, rows = float("inf"), []
                b_lo = np.full(net.n_params, -np.inf)
                b_hi = np.full(net.n_params, np.inf)
            else:
                s_best, rows = largest_box(net_k, data, L, c_lo, c_hi, args.delta, log)
                b_lo, b_hi = uniform_box(net_k, s_best, c_lo, c_hi) if s_best > 0 else (net.flat_params(),) * 2
            c_lo, c_hi = np.maximum(c_lo, b_lo), np.minimum(c_hi, b_hi)
            np.savez(d / "box.npz", lo=b_lo, hi=b_hi, theta=net.flat_params())
            np.savez(out / f"C_{k + 1}.npz", lo=c_lo, hi=c_hi)
            chosen = [r["bound"] for r in rows if r["scale"] == s_best]
            stage["box"] = dict(scale=s_best, search=rows, certified_return=chosen[0] if chosen else J_lb)
            log(f"  retention box: scale {s_best:.4g} (all {net.n_params} parameters bounded alike)")
        summary["stages"][task] = stage
        (out / "summary.json").write_text(json.dumps(summary, indent=2))
        (d / "done").touch()
    log("done")


if __name__ == "__main__":
    main()
