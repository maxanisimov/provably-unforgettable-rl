"""Confidence set of a task's MDP from the environment's transition log, as a dense model dict.

The same construction as the FrozenLake pipeline's ``task_models.confidence_model`` (simultaneous intervals on every
transition probability and every transition's mean reward, holding with probability at least 1 - delta, union bound
over the S * A * S entries, both tails and every count an entry can reach, since PPO collects the data adaptively),
generalised to any number of actions and to the virtual start state, with one difference in the reward interval:
rewards in [0, 1] get the empirical-Bernstein lower end (Maurer & Pontil, 2009, Theorem 4) instead of Hoeffding's,
    r_lo = r_hat - sqrt(2 V_n x / n) - 7 x / (3 (n - 1)),
which is O(x / n) wide when the observed rewards of a transition do not vary (Colosseum's rewards are deterministic
per transition here) where Hoeffding's is O(sqrt(x / n)). Both tails of both kinds of interval share the budget
through the common log term x. States never visited as a source are treated as terminal with value 0 (a lower bound:
rewards are non-negative); untried (s, a) pairs of a visited state get the full interval [0, 1] on every successor,
so the backup takes the lowest-valued state for them.
"""

from __future__ import annotations

import math

import torch
from purl.certified_crl.confidence import kl_interval


def confidence_model(counts: dict, delta: float) -> dict:
    n = torch.tensor(counts["n"], dtype=torch.float64)
    r_sum = torch.tensor(counts["r_sum"], dtype=torch.float64)
    r_sq = torch.tensor(counts["r_sq"], dtype=torch.float64)
    n_states, n_actions, _ = n.shape
    n_sa = n.sum(-1, keepdim=True).expand_as(n)
    total = float(n.sum())
    x = math.log(2 * n_states * n_actions * n_states * total / (delta / 2))
    p_lo, p_hi = kl_interval(n / n_sa.clamp_min(1), n_sa, x)
    r_hat = r_sum / n.clamp_min(1)
    variance = ((r_sq / n.clamp_min(1) - r_hat ** 2).clamp_min(0.0) * n / (n - 1).clamp_min(1))
    half = torch.sqrt(2 * variance * x / n.clamp_min(1)) + 7 * x / (3 * (n - 1).clamp_min(1e-300))
    r_lo = torch.where(n > 1, (r_hat - half).clamp(min=0.0), 0.0)
    observed = n.sum((1, 2)) > 0
    terminal = ~observed
    P_hat = n / n_sa.clamp_min(1)
    untried = n_sa[:, :, 0] == 0
    P_hat[untried] = 0.0
    reward = r_sum.sum(-1) / n_sa[:, :, 0].clamp_min(1)
    idx = terminal.nonzero()[:, 0]
    for t in (p_lo, p_hi, r_lo, P_hat):
        t[idx] = 0.0
    p_lo[idx, :, idx], p_hi[idx, :, idx], P_hat[idx, :, idx] = 1.0, 1.0, 1.0
    reward[idx] = 0.0
    return {"name": "confidence", "terminal": terminal, "start": int(counts["start"]), "gamma": 1.0,
            "P": P_hat, "reward": reward, "P_lo": p_lo, "P_hi": p_hi, "R_lo": r_lo, "delta": float(delta),
            "log_term": x, "transitions": int(counts["transitions"]), "episodes": int(counts["episodes"]),
            "observed_states": int(observed.sum()), "untried_pairs": int((untried & observed[:, None]).sum())}
