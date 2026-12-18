"""Vectorised Monte Carlo rollouts of a softmax MLP policy on MountainCar-v0 dynamics.

These produce *empirical* quantities only (value estimates, returns of sampled policies).
They are never used as evidence of formal guarantees.
"""

from __future__ import annotations

import numpy as np

from . import mountain_car as mc
from .cert_task import DEFAULT_TASK, CertTask
from .networks import MLP, policy_probs


def sample_actions(probs: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    cdf = np.cumsum(probs.astype(np.float64), axis=1)
    u = rng.random(probs.shape[0]) * cdf[:, -1]
    return (u[:, None] >= cdf[:, :-1]).sum(axis=1)


def rollout(policy: MLP, x0, v0, rng: np.random.Generator, max_steps: int = 5000,
            gamma: float = mc.GAMMA, time_limit: int | None = None, greedy: bool = False,
            task: CertTask = DEFAULT_TASK):
    """Run one episode from each start state (all in parallel).

    Returns dict with the discounted return (gamma), the undiscounted return, the number of
    steps, and whether the goal was reached. With `time_limit` episodes are truncated as in
    the Gymnasium benchmark; otherwise they run until termination or `max_steps`.
    Unfinished episodes are flagged; their discounted return is within gamma^max_steps/(1-gamma)
    of the infinite-horizon value.
    """
    x = np.array(x0, dtype=np.float64, copy=True)
    v = np.array(v0, dtype=np.float64, copy=True)
    n = x.shape[0]
    disc_ret = np.zeros(n)
    undisc_ret = np.zeros(n)
    steps = np.zeros(n, dtype=np.int64)
    reached = np.zeros(n, dtype=bool)
    active = np.ones(n, dtype=bool)
    disc = np.ones(n)
    horizon = max_steps if time_limit is None else min(max_steps, time_limit)
    for _ in range(horizon):
        idx = np.flatnonzero(active)
        if idx.size == 0:
            break
        s = np.stack([x[idx], v[idx]], axis=1)
        p = policy_probs(policy, s)
        a = p.argmax(axis=1) if greedy else sample_actions(p, rng)
        x2, v2, done = task.step(x[idx], v[idx], a)
        disc_ret[idx] -= disc[idx]
        undisc_ret[idx] -= 1.0
        disc[idx] *= gamma
        steps[idx] += 1
        x[idx], v[idx] = x2, v2
        reached[idx[done]] = True
        active[idx[done]] = False
    return dict(disc_return=disc_ret, undisc_return=undisc_ret, steps=steps,
                reached=reached, unfinished=active)


def initial_state_returns(policy: MLP, n_episodes: int, seed: int,
                          task: CertTask = DEFAULT_TASK, **kw):
    rng = np.random.default_rng(seed)
    x0, v0 = task.start.sample(n_episodes, rng)
    return rollout(policy, x0, v0, rng, task=task, **kw)


def mc_values(policy: MLP, states: np.ndarray, n_rollouts: int, seed: int,
              max_steps: int = 5000, chunk: int = 400_000, task: CertTask = DEFAULT_TASK):
    """Monte Carlo estimate of V^pi(s) (discounted, no time limit) for each state."""
    rng = np.random.default_rng(seed)
    n = states.shape[0]
    total = np.zeros(n)
    sq = np.zeros(n)
    unfinished = 0
    rep = np.repeat(np.arange(n), n_rollouts)
    for i in range(0, rep.size, chunk):
        sel = rep[i:i + chunk]
        out = rollout(policy, states[sel, 0], states[sel, 1], rng, max_steps=max_steps,
                      task=task)
        np.add.at(total, sel, out["disc_return"])
        np.add.at(sq, sel, out["disc_return"] ** 2)
        unfinished += int(out["unfinished"].sum())
    mean = total / n_rollouts
    var = np.maximum(sq / n_rollouts - mean**2, 0.0)
    return mean, np.sqrt(var / n_rollouts), unfinished


def stopping_envelope(policy: MLP, v_tilde: MLP, states: np.ndarray, n_rollouts: int,
                      seed: int, max_steps: int = 3000, chunk: int = 400_000):
    """Monte Carlo estimate of the optimal-stopping lower envelope

        T*(s) = E[ min_{k >= 0} ( -sum_{t<k} gamma^t + gamma^k V~(s_k) ) ],

    where the minimum ranges over the steps of one rollout of pi from s, and the step at
    termination contributes the realised return (V~ of a terminal state is 0). Each
    rollout's minimum Y satisfies Y = min(V~(s), -1 + gamma Y'), so E[Y] <= T^pi E[Y]:
    T* is a sub-solution of the policy's Bellman equation with T* <= min(V~, V^pi).
    Used only as a regression target for the certificate (not as evidence).
    """
    rng = np.random.default_rng(seed)
    n = states.shape[0]
    total = np.zeros(n)
    rep = np.repeat(np.arange(n), n_rollouts)
    for i in range(0, rep.size, chunk):
        sel = rep[i:i + chunk]
        x = states[sel, 0].copy()
        v = states[sel, 1].copy()
        m = sel.size
        cost = np.zeros(m)
        disc = np.ones(m)
        best = v_tilde.forward(np.stack([x, v], 1))[:, 0]
        active = np.ones(m, bool)
        for _ in range(max_steps):
            idx = np.flatnonzero(active)
            if idx.size == 0:
                break
            s = np.stack([x[idx], v[idx]], 1)
            a = sample_actions(policy_probs(policy, s), rng)
            x2, v2, done = mc.step(x[idx], v[idx], a)
            cost[idx] -= disc[idx]
            disc[idx] *= mc.GAMMA
            x[idx], v[idx] = x2, v2
            cand = cost[idx].copy()
            live = ~done
            if np.any(live):
                cand[live] += disc[idx[live]] * v_tilde.forward(
                    np.stack([x2[live], v2[live]], 1))[:, 0]
            best[idx] = np.minimum(best[idx], cand)
            active[idx[done]] = False
        # unfinished rollouts: stopping later is still allowed; the min so far is valid
        np.add.at(total, sel, best)
    return total / n_rollouts
