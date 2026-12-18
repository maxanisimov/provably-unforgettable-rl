"""Importance-weighted parameter regularisers: EWC, Synaptic Intelligence (SI) and Memory Aware Synapses (MAS).

All three penalise the actor's distance to earlier anchors, weighted per parameter; they differ in the importance.

EWC (Kirkpatrick et al., 2017, PNAS) reuses the project's implementation, ``purl.shared.ewc_ppo``, unchanged:
penalty (lambda / 2) sum_k sum_p F_k,p (theta_p - theta*_k,p)^2 with one term per earlier task k. F_k is the Fisher
diagonal E_s E_{a ~ pi(s)} [(d log pi(a | s) / d theta)^2], estimated by sampling one action in each of 10k states drawn
from task k's training states (the estimator of the existing EWC runs; an unbiased estimate of the exact categorical
Fisher). The penalty term is built exactly as ``ewc_ppo_train`` builds it, so this hook reproduces it bit for bit.

SI (Zenke, Poole & Ganguli, 2017, ICML) ports the path-integral protocol of the authors' code, ganguli-lab/pathint
(MIT, commit 86c5e07, ``pathint/protocols.py: PATH_INT_PROTOCOL`` with ``omega_decay='sum'``):
- every optimiser step adds -g_unreg * delta to the running path integral w, where g_unreg is the gradient of the
  unregularised (PPO) loss and delta the parameter change the optimiser actually made;
- at the end of a task, Omega <- relu(Omega + w / ((theta_end - theta_start)^2 + xi)), w <- 0, anchor <- theta_end;
- the penalty is c * sum_p Omega_p (theta_p - anchor_p)^2 (``pathint/regularizers.py: quadratic_regularizer``).
pathint sets xi per experiment (1e-3 for split MNIST, 0.1 for permuted MNIST); we use 0.1. The penalty's gradient
2 c Omega (theta - anchor) is added to the actor's gradient after the backward pass, which leaves p.grad = g_unreg
exactly before it is added (pathint computes the two gradients separately).

MAS (Aljundi et al., 2018, ECCV) follows the paper and the authors' code (rahafaljundi/MAS-Memory-Aware-Synapses,
commit c3e6a85, no license; consulted, not copied): Omega_t = mean_s |d ||f(s)||_2^2 / d theta| over states s of task t,
with f the actor's output (its logits), computed per state as in the paper (the official code takes |.| of a batch
gradient); importances are summed over tasks (``accumelate_reg_params``) and the anchor is the parameters at the end of
the previous task; the penalty is lambda * sum_p Omega_p (theta_p - anchor_p)^2 (its gradient 2 lambda Omega (theta -
anchor) is what the official optimiser adds). Avalanche's MAS plugin decays Omega by 0.5 instead of summing.

All three regularise the actor only; the critic is fresh on every task.
"""

from __future__ import annotations

import numpy as np
import torch

from purl.frozenlake.core.methods.crl_baselines.base import ContinualMethod
from purl.frozenlake.core.methods.crl_baselines.trainer import (
    StepContext,
    TrainStats,
)
from purl.shared.ewc_ppo import EWCState, compute_ewc_state, ewc_penalty


def _subsample(states: np.ndarray, size: int, seed: int) -> np.ndarray:
    """The subsample compute_ewc_state draws (default_rng(seed), without replacement)."""
    if size < len(states):
        return states[np.random.default_rng(seed).choice(len(states), size=size, replace=False)]
    return states


class EWC(ContinualMethod):
    name = "ewc"

    def __init__(self, cfg, run, actor):
        super().__init__(cfg, run, actor)
        self.ewc_lambda = float(cfg["ewc_lambda"])
        self.fisher_sample_size = int(cfg.get("fisher_sample_size", 10000))
        self.ewc_states: list[EWCState] = []

    def extra_loss(self, ctx: StepContext) -> torch.Tensor | None:
        if not self.ewc_states:
            return None
        ewc_loss = torch.tensor(0.0, device=ctx.obs.device)
        ewc_loss = ewc_loss + ewc_penalty(ctx.actor, self.ewc_states, fisher_key="fisher_actor", star_key="star_actor")
        return (self.ewc_lambda / 2.0) * ewc_loss

    def after_task(self, j: int, stats: TrainStats) -> None:
        state = compute_ewc_state(self.actor, np.asarray(stats.states, dtype=np.float32),
                                  fisher_sample_size=self.fisher_sample_size, seed=1000 * self.run.seed + j)
        names = {n for n, _ in self.actor.named_parameters()}
        if set(state.fisher_actor) != names or set(state.star_actor) != names:
            raise RuntimeError("EWC Fisher keys do not cover the actor's parameters; the penalty would skip some.")
        self.ewc_states.append(state)

    def state_dict(self) -> dict:
        return {**super().state_dict(),
                "ewc_states": [{"fisher": s.fisher_actor, "star": s.star_actor} for s in self.ewc_states]}

    def load_state_dict(self, state: dict, critic_template=None) -> None:
        super().load_state_dict(state, critic_template)
        self.ewc_states = [EWCState(fisher_actor=s["fisher"], star_actor=s["star"]) for s in state["ewc_states"]]

    def storage(self) -> dict:
        base = super().storage()
        extra = 2 * base["inference_params"] * len(self.ewc_states)  # one Fisher diagonal and one anchor per task
        return {**base, "stored_params": base["stored_params"] + extra}


class SI(ContinualMethod):
    name = "si"

    def __init__(self, cfg, run, actor):
        super().__init__(cfg, run, actor)
        self.c = float(cfg["si_c"])
        self.xi = float(cfg.get("si_xi", 0.1))
        params = list(self.actor.parameters())
        self.omega = [torch.zeros_like(p) for p in params]  # Omega: accumulated importance
        self.anchor: list[torch.Tensor] | None = None  # theta at the end of the previous task
        self.w = [torch.zeros_like(p) for p in params]  # running path integral of the current task
        self.task_start = [p.detach().clone() for p in params]
        self._g: list[torch.Tensor] = []
        self._before: list[torch.Tensor] = []

    def before_task(self, j: int) -> None:
        super().before_task(j)
        params = list(self.actor.parameters())
        self.w = [torch.zeros_like(p) for p in params]
        self.task_start = [p.detach().clone() for p in params]

    def penalty(self, params: list[torch.Tensor]) -> torch.Tensor:
        if self.anchor is None:
            return torch.zeros(())
        return sum(((o * (p - a) ** 2).sum() for p, o, a in zip(params, self.omega, self.anchor)), torch.zeros(()))

    def transform_gradients(self, ctx: StepContext) -> None:
        params = ctx.actor_params
        self._g = [p.grad.detach().clone() if p.grad is not None else torch.zeros_like(p) for p in params]
        self._before = [p.detach().clone() for p in params]
        if self.anchor is not None:
            with torch.no_grad():
                for p, o, a in zip(params, self.omega, self.anchor):
                    p.grad.add_(2.0 * self.c * o * (p - a))

    def after_step(self, ctx: StepContext) -> None:
        with torch.no_grad():
            for w, g, before, p in zip(self.w, self._g, self._before, ctx.actor_params):
                w.add_(-g * (p.detach() - before))

    def after_task(self, j: int, stats: TrainStats) -> None:
        params = [p.detach() for p in self.actor.parameters()]
        self.omega = [torch.relu(o + w / ((p - s) ** 2 + self.xi))
                      for o, w, p, s in zip(self.omega, self.w, params, self.task_start)]
        self.anchor = [p.clone() for p in params]
        self.w = [torch.zeros_like(p) for p in params]

    def state_dict(self) -> dict:
        return {**super().state_dict(), "omega": self.omega, "anchor": self.anchor}

    def load_state_dict(self, state: dict, critic_template=None) -> None:
        super().load_state_dict(state, critic_template)
        self.omega, self.anchor = state["omega"], state["anchor"]

    def storage(self) -> dict:
        base = super().storage()
        return {**base, "stored_params": base["stored_params"] + 2 * base["inference_params"]}


def mas_importance(actor: torch.nn.Module, states: np.ndarray) -> list[torch.Tensor]:
    """Omega = mean_s |d ||f(s)||^2 / d theta|, one backward pass per state."""
    params = list(actor.parameters())
    omega = [torch.zeros_like(p) for p in params]
    for s in states:
        out = actor(torch.as_tensor(s, dtype=torch.float32).unsqueeze(0))
        grads = torch.autograd.grad((out ** 2).sum(), params)
        for o, g in zip(omega, grads):
            o.add_(g.abs())
    return [o / len(states) for o in omega]


class MAS(ContinualMethod):
    name = "mas"

    def __init__(self, cfg, run, actor):
        super().__init__(cfg, run, actor)
        self.mas_lambda = float(cfg["mas_lambda"])
        self.sample_size = int(cfg.get("importance_sample_size", 10000))
        self.omega = [torch.zeros_like(p) for p in self.actor.parameters()]
        self.anchor: list[torch.Tensor] | None = None

    def extra_loss(self, ctx: StepContext) -> torch.Tensor | None:
        if self.anchor is None:
            return None
        penalty = sum((o * (p - a) ** 2).sum() for p, o, a in zip(ctx.actor_params, self.omega, self.anchor))
        return self.mas_lambda * penalty

    def after_task(self, j: int, stats: TrainStats) -> None:
        states = _subsample(np.asarray(stats.states, dtype=np.float32), self.sample_size, 1000 * self.run.seed + j)
        new = mas_importance(self.actor, states)
        self.omega = [o + n for o, n in zip(self.omega, new)]
        self.anchor = [p.detach().clone() for p in self.actor.parameters()]

    def state_dict(self) -> dict:
        return {**super().state_dict(), "omega": self.omega, "anchor": self.anchor}

    def load_state_dict(self, state: dict, critic_template=None) -> None:
        super().load_state_dict(state, critic_template)
        self.omega, self.anchor = state["omega"], state["anchor"]

    def storage(self) -> dict:
        base = super().storage()
        return {**base, "stored_params": base["stored_params"] + 2 * base["inference_params"]}
