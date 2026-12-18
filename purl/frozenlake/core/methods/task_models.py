"""Models of a FrozenLake task's dynamics and reward, estimated from the source run's training transitions.

The source run's log (``training_data.pt``) stores the observation, the action and the terminated / truncated / safe
flags of every training step. A transition's next cell is the next row of the log, except where the log cannot say:
- a terminating step enters a hole (safe = 0) or the goal (safe = 1), but the log does not record which cell, so all
  holes are pooled into one absorbing state (HOLE) and the goal into another (GOAL);
- a truncated step's next row is a reset, and PPO resets the environment after its periodic evaluations, so the last
  row of every rollout is dropped as well (chosen by position, not outcome, so no bias).
Training used shaped rewards, so the log holds no task reward. FrozenLake pays 1 exactly when an episode terminates at
the goal, so the observed task reward of a step is terminated * safe.

Three estimates, each a model dict for the certified method (``adapt_certified``):
- ``counts``: maximum likelihood, P = N(s, a, s') / N(s, a). An untried (s, a) is sent to HOLE with reward 0, the
  smallest value any state can have (rewards are non-negative), so the gap is filled pessimistically.
- ``confidence``: every MDP within simultaneous confidence intervals, valid with probability at least 1 - delta.
  Each entry P(s' | s, a) gets a Chernoff (binomial KL) interval and each transition's mean reward a Hoeffding
  interval (rewards in [0, 1]). A union bound covers every entry, both tails and every count an entry could reach,
  because PPO collected the data adaptively. The certificate takes the worst MDP in the set at every step.
- ``neural``: an MLP from the one-hot cell and action to the next-state distribution and the expected reward, fitted
  by maximum likelihood on all transitions (written over the aggregated counts: the same loss, exact full-batch
  gradients). Unlike counts it generalises to untried pairs, for better or worse.
Cells that never occur as a non-terminal state in the data are treated as terminal with value 0 (a lower bound).
"""
from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import torch

# The generic certification code lives in purl/certified_crl (the reusable package). It is imported here
# under the names this module always had, so existing imports from this module keep working.
from purl.certified_crl.confidence import kl_interval  # noqa: F401

N_ACTIONS = 4


def transition_counts(log_path: Path, nrow: int, ncol: int, rollout_steps: int) -> dict:
    """Counts n[s, a, s'] and summed task rewards r_sum[s, a, s'] over the log, with HOLE = nrow*ncol and
    GOAL = nrow*ncol + 1 as the pooled absorbing states."""
    log = {k: np.asarray(v) for k, v in torch.load(log_path, map_location="cpu", weights_only=False).items()}
    obs = log["states"]
    cell = np.rint(obs[:, 0] * (nrow - 1)).astype(np.int64) * ncol + np.rint(obs[:, 1] * (ncol - 1)).astype(np.int64)
    term, trunc, safe = log["terminated"] > 0, log["truncated"] > 0, log["safe"] > 0
    n_cells = nrow * ncol
    hole, goal = n_cells, n_cells + 1
    nxt = np.full(len(cell), -1)
    nxt[:-1] = cell[1:]
    nxt[term] = np.where(safe[term], goal, hole)
    keep = ~(trunc & ~term)  # truncated: the next row is a reset
    keep &= term | ((np.arange(len(cell)) + 1) % rollout_steps != 0)  # rollout ends: PPO may have reset
    keep[-1] &= bool(term[-1])
    s, a, s2 = cell[keep], log["actions"][keep].astype(np.int64), nxt[keep]
    r = (term & safe)[keep].astype(np.float64)
    n_states = n_cells + 2
    n = np.zeros((n_states, N_ACTIONS, n_states))
    r_sum = np.zeros((n_states, N_ACTIONS, n_states))
    np.add.at(n, (s, a, s2), 1.0)
    np.add.at(r_sum, (s, a, s2), r)
    starts = cell[np.r_[True, (term | trunc)[:-1]]]
    observed = np.zeros(n_states, dtype=bool)
    observed[np.unique(s)] = True
    return {"n": torch.tensor(n), "r_sum": torch.tensor(r_sum), "start": int(np.bincount(starts).argmax()),
            "observed": torch.tensor(observed), "nrow": nrow, "ncol": ncol, "transitions": int(keep.sum()),
            "dropped": int((~keep).sum())}


def _base(data: dict, gamma: float, name: str) -> dict:
    terminal = ~data["observed"]  # pooled HOLE / GOAL and never-visited cells: value 0
    return {"name": name, "terminal": terminal, "start": data["start"], "nrow": data["nrow"], "ncol": data["ncol"],
            "gamma": float(gamma), "transitions": data["transitions"]}


def _absorbing(P: torch.Tensor, reward: torch.Tensor, terminal: torch.Tensor):
    idx = terminal.nonzero()[:, 0]
    P, reward = P.clone(), reward.clone()
    P[idx] = 0.0
    P[idx, :, idx] = 1.0
    reward[idx] = 0.0
    return P, reward


def count_model(data: dict, gamma: float) -> dict:
    model = _base(data, gamma, "counts")
    n, r_sum = data["n"], data["r_sum"]
    n_sa = n.sum(-1)
    P = n / n_sa.clamp_min(1)[..., None]
    untried = n_sa == 0
    P[untried] = torch.nn.functional.one_hot(torch.tensor(len(P) - 2), len(P)).double()  # untried: into HOLE
    reward = r_sum.sum(-1) / n_sa.clamp_min(1)
    P, reward = _absorbing(P, reward, model["terminal"])
    return {**model, "P": P, "reward": reward, "untried_pairs": int((untried & ~model["terminal"][:, None]).sum())}


def neural_model(data: dict, gamma: float, hidden: int = 64, steps: int = 10_000, lr: float = 1e-2,
                 seed: int = 0) -> dict:
    model = _base(data, gamma, "neural")
    n, r_sum = data["n"], data["r_sum"]
    n_states = len(n)
    torch.manual_seed(seed)
    net = torch.nn.Sequential(torch.nn.Linear(n_states + N_ACTIONS, hidden), torch.nn.Tanh(),
                              torch.nn.Linear(hidden, n_states + 1)).double()
    pairs = torch.cartesian_prod(torch.arange(n_states), torch.arange(N_ACTIONS))
    inputs = torch.cat([torch.nn.functional.one_hot(pairs[:, 0], n_states),
                        torch.nn.functional.one_hot(pairs[:, 1], N_ACTIONS)], -1).double()
    n_next, r_obs = n.reshape(-1, n_states), r_sum.sum(-1).reshape(-1)
    n_sa = n_next.sum(-1)
    total = n_sa.sum()
    opt = torch.optim.Adam(net.parameters(), lr=lr)
    for _ in range(steps):
        out = net(inputs)
        nll = -(n_next * torch.log_softmax(out[:, :n_states], -1)).sum()
        bce = -(r_obs * torch.nn.functional.logsigmoid(out[:, -1])
                + (n_sa - r_obs) * torch.nn.functional.logsigmoid(-out[:, -1])).sum()
        loss = (nll + bce) / total
        opt.zero_grad()
        loss.backward()
        opt.step()
    with torch.no_grad():
        out = net(inputs)
        P = torch.softmax(out[:, :n_states], -1).reshape(n_states, N_ACTIONS, n_states)
        reward = torch.sigmoid(out[:, -1]).reshape(n_states, N_ACTIONS)
        # the loss of the maximum-likelihood (counts) model is the floor this fit can reach
        p_ml = n_next / n_sa.clamp_min(1)[:, None]
        floor = -(torch.xlogy(n_next, p_ml)).sum() / total
        r_ml = r_obs / n_sa.clamp_min(1)
        floor += -(torch.xlogy(r_obs, r_ml) + torch.xlogy(n_sa - r_obs, 1 - r_ml)).sum() / total
    P, reward = _absorbing(P, reward, model["terminal"])
    return {**model, "P": P, "reward": reward, "fit_loss": float(loss.detach()), "fit_loss_floor": float(floor)}


def confidence_model(data: dict, gamma: float, delta: float = 0.05) -> dict:
    model = {**count_model(data, gamma), "name": "confidence"}
    n, r_sum = data["n"], data["r_sum"]
    n_states = len(n)
    n_sa = n.sum(-1, keepdim=True).expand_as(n)
    total = float(n.sum())
    # Each tail of each entry fails with probability exp(-x). A union bound over the S * A * S entries, both tails and
    # every count up to `total` gives x below, with delta / 2 for the transitions and delta / 2 for the rewards.
    x = math.log(2 * n_states * N_ACTIONS * n_states * total / (delta / 2))
    p_lo, p_hi = kl_interval(n / n_sa.clamp_min(1), n_sa, x)
    r_hat, half_width = r_sum / n.clamp_min(1), torch.sqrt(x / (2 * n.clamp_min(1)))  # Hoeffding, rewards in [0, 1]
    r_lo = torch.where(n > 0, (r_hat - half_width).clamp(min=0.0), 0.0)
    idx = model["terminal"].nonzero()[:, 0]
    for t in (p_lo, p_hi, r_lo):
        t[idx] = 0.0
    p_lo[idx, :, idx], p_hi[idx, :, idx] = 1.0, 1.0
    return {**model, "P_lo": p_lo, "P_hi": p_hi, "R_lo": r_lo, "delta": delta, "log_term": x}


def estimated_model(kind: str, log_path: Path, nrow: int, ncol: int, rollout_steps: int, gamma: float,
                    delta: float = 0.05, neural_steps: int = 10_000, seed: int = 0) -> dict:
    data = transition_counts(log_path, nrow, ncol, rollout_steps)
    if kind == "counts":
        return count_model(data, gamma)
    if kind == "confidence":
        return confidence_model(data, gamma, delta)
    if kind == "neural":
        return neural_model(data, gamma, steps=neural_steps, seed=seed)
    raise ValueError(f"Unknown dynamics model {kind!r}.")
