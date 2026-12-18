"""Return anchors of the continuous MountainCar tasks, for scaled returns (R - b) / (u - b).

Post-hoc analysis with the TRUE MDP (never used by the continual pipeline itself).

- b = -1 / (1 - gamma) = -100: the worst possible return (the goal is never reached), for every task.
- u: the optimal expected discounted return. Every step costs -1 and the dynamics are deterministic, so from a start
  s0 the optimal return is -(1 - gamma^T*) / (1 - gamma) with T* the minimum number of steps to the goal. T* is
  estimated by value iteration on a fine (x, v) grid (bilinear interpolation), whose greedy policy (one-step lookahead
  with the exact successor) is then rolled out in the exact float64 dynamics, together with simple reference
  controllers (energy pumping; braking for valley park); the fastest per start is kept. Every rollout is a feasible
  trajectory, so u is achievable and at most the true optimum (scaled scores can exceed 1 only by that gap).
  u averages over 2,001 equally spaced starts in the start range (x0 uniform, v0 = 0).

    python -m purl.bellman_certificate.scripts.task_anchors --out results/continual/anchors.json
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np

from purl.bellman_certificate import mountain_car as mc
from purl.bellman_certificate.policy_gradient import TASK_GOALS, TASK_STARTS

TASKS = ["right_flag", "left_hill", "valley_park"]
G = mc.GAMMA


def step(task, x, v, a):
    x2, v2, done_right = mc.step(x, v, a)
    return x2, v2, TASK_GOALS[task](x2, v2, done_right)


def value_iteration(task, nx, nv, iters=3000, tol=1e-9):
    xs = np.linspace(mc.MIN_POS, mc.MAX_POS, nx)
    vs = np.linspace(-mc.MAX_SPEED, mc.MAX_SPEED, nv)
    X, V = np.meshgrid(xs, vs, indexing="ij")
    x, v = X.ravel(), V.ravel()
    succ = []
    for a in range(mc.N_ACTIONS):
        x2, v2, done = step(task, x, v, np.full(x.shape, a))
        fx = (x2 - mc.MIN_POS) / (xs[1] - xs[0])
        fv = (v2 + mc.MAX_SPEED) / (vs[1] - vs[0])
        i0 = np.clip(np.floor(fx).astype(np.int64), 0, nx - 2)
        j0 = np.clip(np.floor(fv).astype(np.int64), 0, nv - 2)
        tx, tv = np.clip(fx - i0, 0, 1), np.clip(fv - j0, 0, 1)
        idx = np.stack([i0 * nv + j0, (i0 + 1) * nv + j0, i0 * nv + j0 + 1, (i0 + 1) * nv + j0 + 1], 1)
        w = np.stack([(1 - tx) * (1 - tv), tx * (1 - tv), (1 - tx) * tv, tx * tv], 1)
        succ.append((idx, w, done))
    val = np.zeros(x.size)
    for it in range(iters):
        q = np.stack([-1.0 + G * np.where(d, 0.0, (val[i] * w).sum(1)) for i, w, d in succ])
        new = q.max(0)
        delta = np.abs(new - val).max()
        val = new
        if delta < tol:
            break
    return xs, vs, val.reshape(nx, nv), it + 1


def interp(xs, vs, val, x, v):
    fx = (x - xs[0]) / (xs[1] - xs[0])
    fv = (v - vs[0]) / (vs[1] - vs[0])
    i0 = np.clip(np.floor(fx).astype(np.int64), 0, xs.size - 2)
    j0 = np.clip(np.floor(fv).astype(np.int64), 0, vs.size - 2)
    tx, tv = np.clip(fx - i0, 0, 1), np.clip(fv - j0, 0, 1)
    return ((1 - tx) * (1 - tv) * val[i0, j0] + tx * (1 - tv) * val[i0 + 1, j0]
            + (1 - tx) * tv * val[i0, j0 + 1] + tx * tv * val[i0 + 1, j0 + 1])


def time_to_goal(task, x0, policy, max_steps=1000):
    """Steps to the goal from (x0, 0) under a deterministic policy (max_steps + 1 if never)."""
    x, v = x0.copy(), np.zeros_like(x0)
    T = np.full(x0.size, max_steps + 1)
    active = np.ones(x0.size, bool)
    for t in range(1, max_steps + 1):
        idx = np.flatnonzero(active)
        if idx.size == 0:
            break
        a = policy(x[idx], v[idx])
        x2, v2, done = step(task, x[idx], v[idx], a)
        x[idx], v[idx] = x2, v2
        T[idx[done]] = t
        active[idx[done]] = False
    return T


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--nx", type=int, default=1801)
    ap.add_argument("--nv", type=int, default=1401)
    ap.add_argument("--starts", type=int, default=2001)
    args = ap.parse_args()
    res = {}
    for task in TASKS:
        t0 = time.time()
        xs, vs, val, iters = value_iteration(task, args.nx, args.nv)

        def greedy(x, v, task=task, xs=xs, vs=vs, val=val):
            q = []
            for a in range(mc.N_ACTIONS):
                x2, v2, done = step(task, x, v, np.full(x.shape, a))
                q.append(-1.0 + G * np.where(done, 0.0, interp(xs, vs, val, x2, v2)))
            return np.argmax(np.stack(q, 1), 1)

        controllers = {"value_iteration_greedy": greedy,
                       "pump": lambda x, v: np.where(v >= 0, 2, 0)}
        if task == "valley_park":
            controllers["brake"] = lambda x, v: np.where(v > 1e-3, 0, np.where(v < -1e-3, 2, 1))
        lo, hi = TASK_STARTS[task]
        x0 = np.linspace(lo, hi, args.starts)
        times = {name: time_to_goal(task, x0, pol) for name, pol in controllers.items()}
        best = np.min(np.stack(list(times.values())), 0)
        ret = -(1 - G ** best) / (1 - G)
        res[task] = dict(
            b=-1.0 / (1.0 - G), u=float(ret.mean()), starts=[lo, hi, args.starts],
            T_best_mean=float(best.mean()), T_best_min=int(best.min()), T_best_max=int(best.max()),
            reached_all=bool(np.all(best <= 1000)),
            per_controller={k: dict(mean_return=float((-(1 - G ** T) / (1 - G)).mean()),
                                    best_share=float(np.mean(T == best)), reached=float(np.mean(T <= 1000)))
                            for k, T in times.items()},
            grid=[args.nx, args.nv], vi_iterations=iters,
            vi_value_at_starts=float(interp(xs, vs, val, x0, np.zeros_like(x0)).mean()),
            time_s=time.time() - t0)
        print(task, json.dumps(res[task]), flush=True)
    Path(args.out).write_text(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
