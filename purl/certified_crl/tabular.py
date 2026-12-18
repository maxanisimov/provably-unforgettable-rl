"""Values and certificates on dense tabular models (dicts of tensors).

A model is a dict with ``terminal`` (bool [S]), ``start`` (one int state), optional ``gamma`` and either
``next`` + ``reward`` (deterministic), ``P`` [S, A, S] + ``reward`` [S, A] (stochastic) or ``P_lo``/``P_hi``/``R_lo``
(a confidence set: every backup takes the worst MDP in it). ``live`` lists the non-terminal states whose actor
inputs are ``x``. ``greedy_certificate`` is the robust value over per-state allowed action sets, ``sampled_certificate``
over per-state action-probability intervals; ``point_certificate`` / ``box_certificate`` certify an actor or a
float32 box. ``shortest_distances`` / ``target_action_sets`` need a deterministic model with a single ``goal``."""

from __future__ import annotations

import math

import torch
from .bounds import greedy_allowed, probability_bounds
from .networks import forward


def backup(model: dict, V: torch.Tensor) -> torch.Tensor:
    """Q[s, a] = r(s, a) + gamma E[V(S') | s, a] for a value vector V [S] (or a batch [..., S] for stochastic models)."""
    gamma = model.get("gamma", 1.0)
    if "P_lo" in model:  # confidence set: the worst next-state distribution in it, with the lower transition rewards
        return interval_min(model["R_lo"] + gamma * V, model["P_lo"], model["P_hi"])
    if "P" in model:
        return model["reward"] + gamma * torch.einsum("sap,...p->...sa", model["P"], V)
    return model["reward"] + gamma * V[model["next"]]

def greedy_certificate(model: dict, allowed_live: torch.Tensor, live: torch.Tensor, horizon: int) -> float:
    """Robust lower value L_0(s_0) over the allowed greedy actions (submartingale certificate)."""
    n_states = len(model["terminal"])
    allowed = torch.ones(n_states, allowed_live.shape[-1], dtype=torch.bool)
    allowed[live] = allowed_live
    L = torch.zeros(n_states, dtype=torch.float64)
    for _ in range(horizon):
        Q = backup(model, L)
        L = torch.where(model["terminal"], 0.0, torch.where(allowed, Q, math.inf).min(-1).values)
    return float(L[model["start"]])

def interval_min(Q: torch.Tensor, lo: torch.Tensor, hi: torch.Tensor) -> torch.Tensor:
    """min of p . Q over {lo <= p <= hi, sum(p) = 1}: start at lo, pour the free mass into the lowest-Q actions first."""
    order = torch.argsort(Q.detach(), dim=-1)
    Q_s, lo_s, hi_s = (t.gather(-1, order) for t in (Q, lo, hi))
    room = (hi_s - lo_s).clamp_min(0.0)
    free = (1.0 - lo.sum(-1, keepdim=True)).clamp_min(0.0)
    poured = torch.minimum(room, (free - (torch.cumsum(room, -1) - room)).clamp_min(0.0))
    leftover = (free.squeeze(-1) - poured.sum(-1)).clamp_min(0.0)
    return (lo * Q).sum(-1) + (poured * Q_s).sum(-1) + leftover * Q.min(-1).values

def sampled_certificate(model: dict, lo_live, hi_live, live, horizon: int) -> torch.Tensor:
    """Robust lower value L_0(s_0) over every policy with lo <= pi(. | s) <= hi in the live cells (differentiable)."""
    n_states = len(model["terminal"])
    L = torch.zeros(n_states, dtype=torch.float64)
    for _ in range(horizon):
        Q = backup(model, L)[live]
        L = torch.zeros(n_states, dtype=torch.float64).index_put((live,), interval_min(Q, lo_live, hi_live))
    return L[model["start"]]

def exact_return(model: dict, probs_live: torch.Tensor, live, horizon: int) -> float:
    """Exact expected total reward from the start of the stationary policy probs_live [N, A]."""
    n_states = len(model["terminal"])
    probs = torch.zeros(n_states, probs_live.shape[-1], dtype=torch.float64)
    probs[live] = probs_live.double()
    v = torch.zeros(n_states, dtype=torch.float64)
    for _ in range(horizon):
        v = torch.where(model["terminal"], 0.0, (probs * backup(model, v)).sum(-1))
    return float(v[model["start"]])

def shortest_distances(model: dict) -> torch.Tensor:
    n_states = len(model["terminal"])
    big = 10**9
    dist = torch.full((n_states,), big, dtype=torch.long)
    dist[model["goal"]] = 0
    blocked = model["terminal"][model["next"]] & (model["next"] != model["goal"])
    for _ in range(n_states):
        cand = torch.where(blocked, big, dist[model["next"]]).min(-1).values + 1
        new = torch.where(model["terminal"], dist, torch.minimum(dist, cand))
        if torch.equal(new, dist):
            break
        dist = new
    return dist

def target_action_sets(model: dict, greedy: torch.Tensor, live: torch.Tensor) -> torch.Tensor:
    """[N, A]: target actions per live cell: shortest-path moves into the source policy's certified region.

    The region is the largest set of cells whose greedy source action is a shortest-path move into the region (or onto
    the goal). Any policy that only takes target actions there reaches the goal in D(s_0) steps.
    """
    n_states = len(model["terminal"])
    dist = shortest_distances(model)
    progress = dist[model["next"]] == dist[:, None] - 1
    greedy_full = torch.zeros(n_states, dtype=torch.long)
    greedy_full[live] = greedy
    region = torch.zeros(n_states, dtype=torch.bool)
    region[live] = progress[live, greedy]
    while True:
        succ = model["next"][torch.arange(n_states), greedy_full]
        keep = region & ((succ == model["goal"]) | region[succ])
        if torch.equal(keep, region):
            break
        region = keep
    if not region[model["start"]]:
        raise RuntimeError("The source policy's greedy path is not a shortest path; the target sets do not apply.")
    target = progress & (region[model["next"]] | (model["next"] == model["goal"])) & region[:, None]
    return target[live]

def source_q_values(model: dict, greedy: torch.Tensor, live, horizon: int) -> torch.Tensor:
    """Q_0[s, a] for the live cells: take a at time 0, then follow the greedy source policy for the rest of the horizon."""
    n_states = len(model["terminal"])
    policy = torch.zeros(n_states, dtype=torch.long)
    policy[live] = greedy
    V = torch.zeros(n_states, dtype=torch.float64)
    for _ in range(horizon - 1):
        V = torch.where(model["terminal"], 0.0, backup(model, V).gather(-1, policy[:, None]).squeeze(-1))
    return backup(model, V)[live]

def kappa_action_sets(model: dict, greedy: torch.Tensor, live, horizon: int, target_reward: float, iters: int = 50):
    """Largest kappa whose kappa-optimal action sets (Q_0 within kappa of the greedy action) keep a robust value of at
    least target_reward; returns the sets [N, A] and kappa."""
    Q0 = source_q_values(model, greedy, live, horizon)
    best = Q0.gather(-1, greedy[:, None])

    def sets(kappa):
        return Q0 >= best - kappa

    own = torch.nn.functional.one_hot(greedy, Q0.shape[-1]).bool()  # the source policy's own actions: value exactly J
    if greedy_certificate(model, own, live, horizon) < target_reward:
        raise RuntimeError("The source policy itself does not meet the target.")
    if greedy_certificate(model, sets(0.0), live, horizon) < target_reward:
        return own, 0.0  # tied actions already cost value (e.g. the no-degradation target): keep the own actions
    lo, hi = 0.0, float(Q0.max() - Q0.min()) + 1e-9
    for _ in range(iters):
        mid = 0.5 * (lo + hi)
        lo, hi = (mid, hi) if greedy_certificate(model, sets(mid), live, horizon) >= target_reward else (lo, mid)
    return sets(lo), lo

def point_certificate(model: dict, live, x, theta, horizon: int, cert_cfg: dict) -> float:
    """Certified lower value of the actor at the point theta (greedy or sampled policy) over a confidence set."""
    if cert_cfg["policy"] == "greedy":
        return greedy_certificate(model, greedy_allowed(theta, theta, x, pad=cert_cfg["pad"]), live, horizon)
    probs = torch.softmax(forward(theta, x) / float(cert_cfg["temperature"]), -1)
    return exact_return(model, probs, live, horizon)  # robust value: the backup takes the worst MDP in the set

def box_certificate(model: dict, live, x, box32, horizon: int, cert_cfg: dict) -> float:
    """Certified lower value over a float32 box: of its greedy policies, or of its policies sampled at the temperature."""
    lower, upper = ([t.double() for t in b] for b in box32)
    if cert_cfg["policy"] == "greedy":
        return greedy_certificate(model, greedy_allowed(lower, upper, x, pad=cert_cfg["pad"]), live, horizon)
    lo, hi = probability_bounds(lower, upper, x, float(cert_cfg["temperature"]), pad=cert_cfg["pad"])
    return float(sampled_certificate(model, lo, hi, live, horizon))
