"""Monte Carlo rollouts and REINFORCE gradients for MountainCar tasks with different goals.

``TASK_GOALS`` maps a task name to its termination test on the successor state (vectorised),
and ``TASK_STARTS`` to its start range (at rest, x0 uniform on the range):

* ``right_flag``: MountainCar-v0 (x >= 0.5 and v >= 0), start [-0.6, -0.4];
* ``left_hill``: x <= -1.0, start [-0.6, -0.4];
* ``valley_park``: stopped on the valley floor (x in [-0.65, -0.4], |v| <= 8e-4), start [0.2, 0.4].

``left_hill`` and ``valley_park`` use ``task_goal`` from
``purl/discrete_state_envs/mountain_car/continuous_tasks.py``, the same predicate as the
Gymnasium environments. The physics is the same vectorised replica of Gymnasium's step for all.
"""

from __future__ import annotations

import numpy as np

from purl.discrete_state_envs.mountain_car.continuous_tasks import TASKS, task_goal

from . import mountain_car as mc
from .networks import MLP, policy_probs
from .rollouts import sample_actions

TASK_GOALS = {
    "right_flag": lambda x, v, done_right: done_right,
    "left_hill": lambda x, v, done_right: task_goal("left_hill", x, v),
    "valley_park": lambda x, v, done_right: task_goal("valley_park", x, v),
}
TASK_STARTS = {name: TASKS[name].start_position_range for name in TASK_GOALS}


def rollout_task(policy: MLP, n: int, rng: np.random.Generator, task: str = "right_flag",
                 max_steps: int = 10_000, record: bool = False):
    """n episodes from the initial distribution; returns per-episode outcomes (and steps)."""
    goal = TASK_GOALS[task]
    low, high = TASK_STARTS[task]
    x = rng.uniform(low, high, size=n)  # the same draw as mc.sample_initial_states
    v = np.zeros(n)
    active = np.ones(n, bool)
    disc_ret = np.zeros(n)
    disc = np.ones(n)
    steps = np.zeros(n, dtype=np.int64)
    reached = np.zeros(n, bool)
    S, A, ID, TT = [], [], [], []
    for t in range(max_steps):
        idx = np.flatnonzero(active)
        if idx.size == 0:
            break
        s = np.stack([x[idx], v[idx]], 1)
        a = sample_actions(policy_probs(policy, s), rng)
        if record:
            S.append(s), A.append(a), ID.append(idx), TT.append(np.full(idx.size, t))
        x2, v2, done_right = mc.step(x[idx], v[idx], a)
        done = goal(x2, v2, done_right)
        disc_ret[idx] -= disc[idx]
        disc[idx] *= mc.GAMMA
        steps[idx] += 1
        x[idx], v[idx] = x2, v2
        reached[idx[done]] = True
        active[idx[done]] = False
    out = dict(disc_return=disc_ret, steps=steps, reached=reached, unfinished=active)
    if record:
        out["record"] = tuple(np.concatenate(z) for z in (S, A, ID, TT))
    return out


def reinforce_gradient(policy: MLP, n: int, seed: int, task: str = "right_flag",
                       max_steps: int = 10_000) -> np.ndarray:
    """REINFORCE estimate of d E_mu[sum_t gamma^t r_t] / d theta (flat parameter order).

    Uses the discounted reward-to-go and a per-time-step mean baseline. Episodes still running
    at max_steps are treated as ending there (bias at most gamma^max_steps / (1 - gamma)).
    """
    import torch

    torch.set_num_threads(1)
    rng = np.random.default_rng(seed)
    out = rollout_task(policy, n, rng, task, max_steps, record=True)
    S, A, ID, TT = out["record"]
    T_ep = out["steps"]
    g = mc.GAMMA
    disc_rtg = -(g ** TT - g ** T_ep[ID]) / (1 - g)
    base = np.zeros(TT.max() + 1)
    np.add.at(base, TT, disc_rtg)
    base /= np.maximum(np.bincount(TT), 1)
    adv = disc_rtg - base[TT]
    theta = torch.tensor(policy.flat_params(), dtype=torch.float64, requires_grad=True)
    grad = torch.zeros_like(theta)
    shapes = [(w.shape, b.shape) for w, b in zip(policy.weights, policy.biases)]
    center = torch.tensor(policy.in_center)
    scale = torch.tensor(policy.in_scale)
    for i in range(0, S.shape[0], 500_000):
        obs = torch.tensor(S[i:i + 500_000].astype(np.float32).astype(np.float64))
        h = (obs - center) / scale
        if policy.n_tasks:
            h = torch.cat([h, torch.tensor(policy.task_inputs(h.shape[0]))], dim=1)
        k = 0
        for li, (ws, bs) in enumerate(shapes):
            W = theta[k:k + int(np.prod(ws))].view(ws)
            k += int(np.prod(ws))
            b = theta[k:k + bs[0]]
            k += bs[0]
            h = h @ W.T + b
            if li < len(shapes) - 1:
                h = torch.relu(h)
        logp = torch.log_softmax(h, -1).gather(1, torch.tensor(A[i:i + 500_000])[:, None])[:, 0]
        obj = (torch.tensor(adv[i:i + 500_000]) * logp).sum() / n
        (gr,) = torch.autograd.grad(obj, theta)
        grad += gr
    return grad.numpy()
