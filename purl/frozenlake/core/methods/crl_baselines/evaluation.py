"""Evaluation helpers: the exact optimum of a task (for normalising learning curves) and Monte Carlo returns.

The headline returns are exact (``continual_certified.policy_returns``: the deployed float32 policy evaluated on the true
model by backward induction over the T = 50 steps). The true models are used as evaluators only; no baseline sees them.
``monte_carlo_return`` is the independent check the task specification asks for: the mean discounted return of
N episodes in the real environment, sum_{t < T} gamma^t r_{t+1}, with its standard error.

Seeding: every (run seed, task i, after-task j, policy) gets its own ``SeedSequence``, split into environment reset seeds
and a separate torch generator for action sampling, so episodes are not shared across runs or evaluation points (the
eval-seed overlap of earlier pipelines) and actions are not correlated with transitions. Neither touches the global
generators.
"""

from __future__ import annotations

import math

import numpy as np
import torch

from purl.frozenlake.core.methods.adapt_certified import backup
from purl.frozenlake.core.methods.source_train import make_env_from_layout


def optimal_return(model: dict, horizon: int) -> float:
    """Exact optimal expected discounted return from the start over the horizon (finite-horizon value iteration)."""
    v = torch.zeros(len(model["terminal"]), dtype=torch.float64)
    for _ in range(horizon):
        v = torch.where(model["terminal"], 0.0, backup(model, v).max(-1).values)
    return float(v[model["start"]])


def monte_carlo_return(policy: torch.nn.Module, env_map: list[str], task_num: float, dyn: dict, horizon: int,
                       gamma: float, episodes: int, seed_keys: list[int], sampled: bool,
                       temperature: float = 1.0) -> tuple[float, float]:
    """Mean and standard error of the discounted episode return of the greedy (or sampled) policy."""
    env = make_env_from_layout(env_map, horizon, task_num=float(task_num), shaped=False, **dyn)
    env_seq, action_seq = np.random.SeedSequence([int(k) for k in seed_keys]).spawn(2)
    reset_seeds = env_seq.generate_state(episodes)
    gen = torch.Generator().manual_seed(int(action_seq.generate_state(1)[0]))
    cache: dict[bytes, tuple[int, torch.Tensor]] = {}
    returns = np.zeros(episodes)
    for e in range(episodes):
        obs, _ = env.reset(seed=int(reset_seeds[e]))
        total, discount, done = 0.0, 1.0, False
        while not done:
            key = obs.tobytes()
            if key not in cache:
                with torch.no_grad():
                    logits = policy(torch.as_tensor(obs, dtype=torch.float32).unsqueeze(0))[0]
                cache[key] = (int(logits.argmax()), torch.softmax(logits / temperature, -1))
            greedy, probs = cache[key]
            action = int(torch.multinomial(probs, 1, generator=gen).item()) if sampled else greedy
            obs, reward, terminated, truncated, _ = env.step(action)
            total += discount * float(reward)
            discount *= gamma
            done = terminated or truncated
        returns[e] = total
    env.close()
    se = float(returns.std(ddof=1) / math.sqrt(episodes)) if episodes > 1 else float("nan")
    return float(returns.mean()), se
