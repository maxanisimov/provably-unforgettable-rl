"""Data-only certified performance retention for the continual MountainCar sequence (``--certificate-model data``).

No model and no confidence set is used. After task j the deployed policy pi_j = softmax(f(s, e_j) / tau) is rolled
out for ``--data-episodes`` episodes in task j; the exact kernel is only *sampled*, as the environment would be. For a
box Theta of actor parameters, ``certified_crl.bounds.probability_bounds`` (sound interval bounds of the softmax over
Theta) gives p_lo(s, a) <= pi_theta(a | s, e_j) for every theta in Theta. With cost -1 per step before the goal, shifted
by +1, per-decision importance sampling with these box-uniform weights gives, for every theta in Theta at once,

    J_j(theta) >= -H + E_{pi_j}[ Y ],    Y = (H - T) * prod_{t<T} p_lo(s_t, a_t) / pi_j(a_t | s_t)  in [0, H],

with T the time the goal is reached (T = H if it is not): the dynamics cancel in the trajectory likelihood ratio. The
expectation is bounded below by empirical Bernstein over the i.i.d. episodes, with a union bound over the scale grid
SCALES, which is fixed in advance (probability >= 1 - delta per task).

Boxes: B_j(s) = [theta_j - s r, theta_j + s r] cap C_{j-1}, r = max(|theta_j|, 1e-3) elementwise, with the first-layer
weights of the other tasks' id inputs free (they multiply an exact 0 on task j; ``networks.free_parameters``).
Retention target L_j = -H + rho (Jlb_j(theta_j) + H), Jlb_j(theta_j) the on-policy bound at theta_j itself. The
largest grid scale whose bound (on the float32, inward-rounded box) is >= L_j gives B_j, and C_j = C_{j-1} cap B_j.
Since C_K is inside every B_j, every guarantee holds for the final actor; earlier tasks are never re-certified.

The guarantee covers the deployed stochastic policy softmax(f / tau) in exact arithmetic on the float32 parameters
(float32 rounding inside the deployed softmax and sampler is not modelled). The exact kernels are used only to
sample episodes and to report achieved returns.
"""

from __future__ import annotations

import json
import math
import time
from pathlib import Path

import numpy as np
import torch

from purl.certified_crl.bounds import probability_bounds
from purl.certified_crl.networks import free_parameters, to_float32_box

SCALES = 1e-5 * 2.0 ** (np.arange(81) / 4.0)  # fixed before any data; the union bound runs over all of them
SEED_TAG = 7_919


def deployed_probs(actor, x: torch.Tensor, tau: float) -> np.ndarray:
    """softmax(f(x) / tau) of the float32 actor, evaluated in float64."""
    with torch.no_grad():
        h = x.double()
        for layer in actor:
            if isinstance(layer, torch.nn.Linear):
                h = h @ layer.weight.double().T + layer.bias.double()
            else:
                h = layer(h)
        return torch.softmax(h / tau, dim=1).numpy()


class Sampler:
    """Episodes of a stationary policy in one task, sampled from the task's kernel (as the environment does)."""

    def __init__(self, exact, horizon: int) -> None:
        P = exact.P  # [S, A, S]
        self.H, self.mu, self.goal = horizon, exact.mu, np.asarray(exact.goal, bool)
        n_s, n_a, _ = P.shape
        k = int((P > 0).sum(-1).max())
        self.succ = np.zeros((n_s, n_a, k), np.int64)
        self.cum = np.ones((n_s, n_a, k))
        for s in range(n_s):
            for a in range(n_a):
                nz = np.flatnonzero(P[s, a])
                self.succ[s, a, :nz.size] = nz
                self.succ[s, a, nz.size:] = nz[-1]
                self.cum[s, a, :nz.size] = np.cumsum(P[s, a, nz])
        self.cum[..., -1] = np.maximum(self.cum[..., -1], 1.0)

    def collect(self, probs: np.ndarray, n: int, rng: np.random.Generator) -> dict:
        S = np.zeros((n, self.H), np.int16)
        A = np.zeros((n, self.H), np.int8)
        M = np.zeros((n, self.H), bool)
        T = np.full(n, self.H, np.int64)
        s = rng.choice(self.mu.size, size=n, p=self.mu / self.mu.sum())
        active = ~self.goal[s]
        T[~active] = 0
        pcum = np.cumsum(probs, axis=1)
        for t in range(self.H):
            i = np.flatnonzero(active)
            if i.size == 0:
                break
            a = np.minimum((rng.random(i.size)[:, None] > pcum[s[i]]).sum(1), probs.shape[1] - 1)
            S[i, t], A[i, t], M[i, t] = s[i], a, True
            j = np.minimum((rng.random(i.size)[:, None] > self.cum[s[i], a]).sum(1), self.succ.shape[2] - 1)
            s[i] = self.succ[s[i], a, j]
            reached = self.goal[s[i]]
            T[i[reached]] = t + 1
            active[i[reached]] = False
        return {"S": S, "A": A, "M": M, "T": T}


def lcb(y: np.ndarray, delta: float, value_range: float) -> float:
    """Empirical Bernstein lower confidence bound (Maurer & Pontil 2009) on E[y], y in [0, value_range]."""
    n, ln = y.size, math.log(2.0 / delta)
    return float(y.mean() - math.sqrt(2 * y.var(ddof=1) * ln / n) - 7 * value_range * ln / (3 * (n - 1)))


def data_bound(p_lo: np.ndarray, p_beh: np.ndarray, data: dict, horizon: int, delta: float) -> float:
    """J >= -H + LCB(Y) for every policy whose probabilities are >= p_lo (state x action tables)."""
    with np.errstate(divide="ignore"):
        logr = np.log(np.maximum(p_lo, 0.0)) - np.log(p_beh)
    S, A, M = data["S"].astype(np.int64), data["A"].astype(np.int64), data["M"]
    logw = np.where(M, logr[S, A], 0.0).sum(1)
    Y = (horizon - data["T"]) * np.exp(np.minimum(logw, 0.0))
    return -horizon + lcb(Y, delta, horizon)


def certify_stage(k, actor, region32, certificates, exact_tasks, features, n_states, task_names, horizon, seed_dir,
                  args) -> None:
    """After task k: check every earlier guarantee at the actor (exact model, reporting only), then (except after the
    last task) collect task k's data, set its target and certify B_k; append to `certificates`, write
    certificates.json (one record per stage) and region_after_<task>.pt."""
    start = time.time()
    tau, delta = args.data_temperature, args.data_delta
    xs = [torch.as_tensor(features[c * n_states:(c + 1) * n_states]).double() for c in range(len(task_names))]
    deployed = [deployed_probs(actor, xs[c], tau) for c in range(len(task_names))]
    stage = {"after_task": task_names[k], "deployed_temperature": tau,
             "deployed_returns": {task_names[c]: exact_tasks[c].evaluate(deployed[c])[0] for c in range(len(task_names))},
             "earlier_tasks_data": []}
    if region32 is not None:
        stage["actor_inside_region"] = all(bool(((p.detach() >= l) & (p.detach() <= u)).all())
                                           for p, l, u in zip(actor.parameters(), *region32))
        if not stage["actor_inside_region"]:
            raise RuntimeError("The actor left the certified region.")
    for c in certificates:
        achieved = stage["deployed_returns"][task_names[c["task"]]]
        stage["earlier_tasks_data"].append({"task": task_names[c["task"]], "guaranteed": c["guaranteed"],
                                            "certified": c["certified"], "achieved_deployed_return": achieved,
                                            "holds": achieved >= c["guaranteed"] - 1e-9})
    if k < len(task_names) - 1:
        rng = np.random.default_rng(np.random.SeedSequence([args.seed, SEED_TAG, k]))
        data = Sampler(exact_tasks[k], horizon).collect(deployed[k], args.data_episodes, rng)
        np.savez_compressed(seed_dir / f"data_{task_names[k]}.npz", **data)
        K = len(SCALES)
        point = data_bound(deployed[k], deployed[k], data, horizon, delta / K)
        target = -horizon + args.retain_fraction * (point + horizon)
        theta = [p.detach().double() for p in actor.parameters()]
        free = free_parameters(theta, xs[k])
        outer = None if region32 is None else [[t.double() for t in b] for b in region32]

        def box(s):
            lower, upper = [], []
            for i, (t, f) in enumerate(zip(theta, free)):
                r = s * t.abs().clamp(min=1e-3)
                lo = torch.where(f, torch.full_like(t, -math.inf), t - r)
                hi = torch.where(f, torch.full_like(t, math.inf), t + r)
                if outer is not None:
                    lo, hi = torch.maximum(lo, outer[0][i]), torch.minimum(hi, outer[1][i])
                lower.append(lo)
                upper.append(hi)
            return to_float32_box(lower, upper)

        rows = []

        def bound_of(s):
            lower32, upper32 = box(s)
            p_lo, _ = probability_bounds([t.double() for t in lower32], [t.double() for t in upper32], xs[k], tau)
            value = data_bound(p_lo.numpy(), deployed[k], data, horizon, delta / K)
            rows.append({"scale": float(s), "bound": value})
            return value, (lower32, upper32)

        if point <= -horizon:  # nothing to retain: every policy has J >= -H, so B_k is the whole space
            scale, certified, target = math.inf, float(-horizon), float(-horizon)
            lower32 = [torch.full_like(t, -math.inf).float() for t in theta]
            upper32 = [torch.full_like(t, math.inf).float() for t in theta]
            if outer is not None:
                lower32, upper32 = [t.float() for t in outer[0]], [t.float() for t in outer[1]]
        lo_i, hi_i, i = -1, K, 24
        while point > -horizon:  # exponential search, then bisection on the grid (the bound is monotone in s: nested boxes)
            if bound_of(SCALES[i])[0] >= target:
                lo_i = i
                if i == K - 1:
                    break
                i = min(i + 8, K - 1)
            else:
                hi_i = i
                break
        while point > -horizon and hi_i - lo_i > 1:
            mid = (lo_i + hi_i) // 2
            lo_i, hi_i = (mid, hi_i) if bound_of(SCALES[mid])[0] >= target else (lo_i, mid)
        if point > -horizon:
            scale = float(SCALES[lo_i]) if lo_i >= 0 else 0.0
            certified, (lower32, upper32) = bound_of(scale)
        if certified < target - 1e-9:
            raise RuntimeError(f"No certified box for {task_names[k]} (point bound {certified:.3f} < {target:.3f}).")
        new_region = (lower32, upper32) if region32 is None else (
            [torch.maximum(a, b) for a, b in zip(region32[0], lower32)],
            [torch.minimum(a, b) for a, b in zip(region32[1], upper32)])
        certificates.append({"task": k, "guaranteed": target, "certified": certified, "region32": new_region})
        torch.save({"lower": new_region[0], "upper": new_region[1]}, seed_dir / f"region_after_{task_names[k]}.pt")
        stage["certificate"] = {
            "episodes": int(args.data_episodes), "delta": delta, "grid_size": K,
            "data_goal_rate": float((data["T"] < horizon).mean()),
            "data_mean_return": float(-np.minimum(data["T"], horizon).mean()),
            "point_bound": point, "target": target, "scale": scale, "certified": certified, "search": rows,
            "unbounded_parameters": int(sum(int(f.sum()) for f in free)), "seconds": round(time.time() - start, 1)}
        print(f"seed {args.seed}: {task_names[k]} data-only certificate: point bound {point:.2f}, target {target:.2f}, "
              f"box scale {scale:.3g}, certified {certified:.2f} ({time.time() - start:.0f} s)", flush=True)
    path = Path(seed_dir) / "certificates.json"
    history = json.loads(path.read_text()) if path.exists() else []
    path.write_text(json.dumps([*history, stage], indent=1, default=float))
