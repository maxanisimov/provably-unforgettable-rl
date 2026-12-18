"""Per-parameter importance of the shared actor, used to bias the certified box (LID) search.

Every estimator returns one float64 tensor per actor parameter, in ``actor.parameters()`` order (the order the box
search, ``adapt_certified.forward`` and the PGD projection use). Importance only steers which box the search finds;
it never enters a certificate.

Current task (the primary setting: no data from future tasks):
- ``empirical_fisher``: the diagonal empirical Fisher F_p = mean_t (d log pi(a_t | s_t) / d theta_p)^2 over logged
  state-action pairs, as the reference implementation computes it (``FisherTrainer._compute_fisher_diagonal`` in
  leoelm/ProvablySafeModelUpdates: squared per-sample gradients of the log-likelihood of the observed label). In RL the
  observed "label" is the action the behaviour policy took, so on on-policy data it estimates the true Fisher
  E_s E_{a ~ pi(s)} [...] of EWC; ``adapt_certified.state_distribution_fisher`` computes that exactly instead. Pairs are
  deduplicated (one backward pass per distinct (cell, action)), so the estimate is exact for the logged data.
- ``OnlineSI``: Synaptic Intelligence (Zenke, Poole & Ganguli, 2017) as the project's port of the authors' pathint code
  computes it (``crl_baselines.regularizers.SI`` with c = 0, so it adds no penalty): during the task's own PPO run every
  optimiser step adds -g * delta to a path integral w (g the unclipped gradient of PPO's actor loss, delta the change the
  optimiser and the PGD projection made), and at the end Omega = relu(w / ((theta_end - theta_start)^2 + xi)).

Lookahead (a separate setting with extra information: a small buffer from the upcoming task, collected by a stated
behaviour policy, see ``lookahead.collect_lookahead_buffer``):
- ``empirical_fisher`` on the buffer's pairs: how sensitive the current policy's action probabilities are, at the next
  task's states, to each parameter. It says nothing about which direction improves the next task.
- ``policy_gradient``: a REINFORCE estimate g of the gradient of the next task's training objective (discounted
  return-to-go of the rewards the learner observes, normalised as PPO normalises advantages) at the current parameters;
  importance |g_p|, direction sign(g_p). |g_p| d_p is the first-order gain of moving parameter p by d_p, so a box wide
  along large |g_p| admits larger first-order improvement. It is a noisy local estimate from a small buffer, not a
  guarantee of next-task utility.
- ``lookahead_si``: the reference implementation's short-adaptation SI (``SITrainer.compute_rashomon_set`` +
  ``SITracker``): a copy of the actor takes ``steps`` Adam steps on the buffer and accumulates the raw path integral
  omega += g * (-delta) after every step (no normalisation by the total displacement, unlike Zenke's per-task Omega).
  Here the adaptation loss is PPO's clipped surrogate on the buffer (behaviour log-probabilities recorded at collection),
  the RL counterpart of the reference code's cross-entropy steps.

``select_by_rank`` turns scores into an exact-count mask with a seeded random tie-break. The reference code thresholds
at a quantile with strict inequalities, which selects far fewer than the requested fraction when many scores tie (63%
of the task-1 actor's weights have exactly zero Fisher: units that are inactive in every visited cell).
"""

from __future__ import annotations

import math

import numpy as np
import torch

from purl.frozenlake.core.methods.adapt_certified import forward
from purl.frozenlake.core.methods.crl_baselines.regularizers import SI

Params = list[torch.Tensor]


def _as_inputs(states) -> torch.Tensor:
    # observations are float32 (CoordObsWrapper); held in float64 exactly, as adapt_certified.state_inputs does
    return torch.as_tensor(np.asarray(states, dtype=np.float32)).double()


def empirical_fisher(theta: Params, states, actions) -> Params:
    """Diagonal empirical Fisher of softmax(f_theta) over logged pairs: mean_t (d log pi(a_t | s_t) / d theta)^2."""
    params = [p.detach().double().clone().requires_grad_(True) for p in theta]
    s = _as_inputs(states)
    a = torch.as_tensor(np.asarray(actions), dtype=torch.long)
    if len(s) == 0:
        raise ValueError("empirical_fisher needs at least one state-action pair.")
    pairs, counts = torch.unique(torch.cat([s, a[:, None].double()], 1), dim=0, return_counts=True)
    weight = counts.double() / counts.sum()
    log_pi = torch.log_softmax(forward(params, pairs[:, :-1]), -1)
    chosen = log_pi[torch.arange(len(pairs)), pairs[:, -1].long()]
    fisher = [torch.zeros_like(p) for p in params]
    for k in range(len(pairs)):
        grads = torch.autograd.grad(chosen[k], params, retain_graph=k < len(pairs) - 1)
        for f, g in zip(fisher, grads):
            f.add_(weight[k] * g ** 2)
    return [f.detach() for f in fisher]


class OnlineSI:
    """Zenke et al.'s per-task SI importance, tracked during one PPO run through the trainer's hooks.

    ``transform_gradients`` must run after the backward pass (it records the unclipped gradient and the parameters
    before the step) and ``after_step`` after the optimiser step *and* any projection, so that the path integral uses
    the parameter change actually made."""

    def __init__(self, actor: torch.nn.Module, xi: float = 0.1):
        self._si = SI({"si_c": 0.0, "si_xi": float(xi)}, None, actor)  # c = 0: tracking only, no penalty
        self._si.before_task(0)
        self.actor = actor

    def transform_gradients(self, ctx) -> None:
        self._si.transform_gradients(ctx)

    def after_step(self, ctx) -> None:
        self._si.after_step(ctx)

    def importance(self) -> Params:
        """Omega = relu(w / ((theta_end - theta_start)^2 + xi)) for the run so far (call once, at the end)."""
        self._si.after_task(0, None)
        return [o.detach().double().clone() for o in self._si.omega]


def discounted_returns(rewards, dones, gamma: float) -> tuple[np.ndarray, int]:
    """Discounted return-to-go of every step that belongs to a finished episode; returns (G, n_kept). Steps after the
    buffer's last episode end are dropped (their return is unknown)."""
    rewards, dones = np.asarray(rewards, dtype=np.float64), np.asarray(dones, dtype=bool)
    ends = np.flatnonzero(dones)
    if len(ends) == 0:
        raise ValueError("The lookahead buffer holds no finished episode; collect more transitions.")
    n = int(ends[-1]) + 1
    G = np.zeros(n)
    running = 0.0
    for t in reversed(range(n)):
        running = rewards[t] + (0.0 if dones[t] else gamma * running)
        G[t] = running
    return G, n


def _normalised_advantage(buffer: dict, gamma: float) -> tuple[torch.Tensor, int]:
    G, n = discounted_returns(buffer["rewards"], buffer["dones"], gamma)
    A = torch.as_tensor(G)
    return (A - A.mean()) / (A.std(unbiased=False) + 1e-8), n


def policy_gradient(theta: Params, buffer: dict, gamma: float) -> Params:
    """REINFORCE estimate of the gradient of the next task's objective at theta from an on-policy buffer collected by
    softmax(f_theta) (temperature 1): mean_t A_t d log pi(a_t | s_t) / d theta, A the normalised return-to-go."""
    if float(buffer.get("temperature", 1.0)) != 1.0:
        raise ValueError("policy_gradient needs a buffer sampled from softmax(f_theta) at temperature 1.")
    A, n = _normalised_advantage(buffer, gamma)
    params = [p.detach().double().clone().requires_grad_(True) for p in theta]
    s = _as_inputs(buffer["states"][:n])
    a = torch.as_tensor(np.asarray(buffer["actions"][:n]), dtype=torch.long)
    log_pi = torch.log_softmax(forward(params, s), -1)[torch.arange(n), a]
    grads = torch.autograd.grad((log_pi * A).mean(), params)
    return [g.detach() for g in grads]


def lookahead_si(theta: Params, buffer: dict, gamma: float, steps: int = 50, lr: float = 1e-3,
                 clip: float = 0.2) -> Params:
    """Raw SI path integral of a short adaptation on the buffer (reference implementation's SITracker): ``steps`` full-batch
    Adam steps on PPO's clipped surrogate, omega += g * (-delta) after each. Returns relu(omega)."""
    A, n = _normalised_advantage(buffer, gamma)
    A = A.float()
    params = [p.detach().float().clone().requires_grad_(True) for p in theta]
    s = torch.as_tensor(np.asarray(buffer["states"][:n], dtype=np.float32))
    a = torch.as_tensor(np.asarray(buffer["actions"][:n]), dtype=torch.long)
    old_logp = torch.as_tensor(np.asarray(buffer["logp"][:n], dtype=np.float32))
    opt = torch.optim.Adam(params, lr=lr)
    omega = [torch.zeros_like(p, dtype=torch.float64) for p in params]
    for _ in range(int(steps)):
        logp = torch.log_softmax(forward(params, s), -1)[torch.arange(n), a]
        ratio = torch.exp(logp - old_logp)
        loss = -torch.min(ratio * A, torch.clamp(ratio, 1 - clip, 1 + clip) * A).mean()
        opt.zero_grad()
        loss.backward()
        grads = [p.grad.detach().clone() for p in params]
        before = [p.detach().clone() for p in params]
        opt.step()
        with torch.no_grad():
            for o, g, b, p in zip(omega, grads, before, params):
                o.add_((g * -(p - b)).double())
    return [o.clamp_min(0.0) for o in omega]


def random_importance(theta: Params, seed: int) -> Params:
    """Control: i.i.d. uniform scores (a random mask of the same size)."""
    gen = torch.Generator().manual_seed(int(seed))
    return [torch.rand(p.shape, generator=gen, dtype=torch.float64) for p in theta]


def normalise(scores: Params, mask: list[torch.Tensor]) -> Params:
    """beta / mean(beta over the mask), zero outside the mask: mean 1 over the parameters the box search moves."""
    flat = torch.cat([s[m].reshape(-1) for s, m in zip(scores, mask)])
    mean = float(flat.mean()) if flat.numel() else 0.0
    if not math.isfinite(mean):
        raise ValueError("Importance scores are not finite.")
    if mean <= 0:
        return [torch.zeros_like(s, dtype=torch.float64) for s in scores]
    return [torch.where(m, s.double() / mean, 0.0) for s, m in zip(scores, mask)]


def select_by_rank(scores: Params, eligible: list[torch.Tensor], fraction: float, which: str,
                   seed: int) -> tuple[list[torch.Tensor], dict]:
    """Mask of exactly round(fraction * n_eligible) eligible parameters with the largest (``which='top'``) or smallest
    (``'bottom'``) scores; ties are broken by a seeded random key."""
    if which not in ("top", "bottom"):
        raise ValueError(f"which must be 'top' or 'bottom', got {which!r}.")
    if not 0.0 <= fraction <= 1.0:
        raise ValueError("fraction must lie in [0, 1].")
    flat = torch.cat([s.detach().double()[e].reshape(-1) for s, e in zip(scores, eligible)]).numpy()
    if not np.isfinite(flat).all():
        raise ValueError("Importance scores are not finite.")
    n = len(flat)
    k = int(round(fraction * n))
    key = np.random.default_rng(int(seed)).random(n)
    order = np.lexsort((key, flat))  # ascending by score, ties by the random key
    chosen = order[n - k:] if which == "top" else order[:k]
    picked = np.zeros(n, dtype=bool)
    picked[chosen] = True
    masks, offset = [], 0
    for s, e in zip(scores, eligible):
        m = torch.zeros(s.shape, dtype=torch.bool)
        count = int(e.sum())
        m[e] = torch.as_tensor(picked[offset:offset + count])
        masks.append(m)
        offset += count
    info = {"selected": k, "eligible": n, "fraction": fraction, "which": which}
    if 0 < k < n:
        threshold = flat[chosen].min() if which == "top" else flat[chosen].max()
        info.update(threshold=float(threshold), tied_at_threshold=int((flat == threshold).sum()))
    return masks, info


def summary(scores: Params, mask: list[torch.Tensor]) -> dict:
    flat = torch.cat([s.double()[m].reshape(-1) for s, m in zip(scores, mask)])
    if flat.numel() == 0:
        return {"count": 0}
    top = flat.sort(descending=True).values
    total = float(top.sum())
    k = max(1, int(round(0.05 * len(top))))
    return {"count": int(flat.numel()), "finite": bool(torch.isfinite(flat).all()),
            "zero_fraction": float((flat == 0).double().mean()), "mean": float(flat.mean()),
            "median": float(flat.median()), "max": float(top[0]),
            "top5pct_share": float(top[:k].sum() / total) if total > 0 else 0.0}
