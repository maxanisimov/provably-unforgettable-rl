"""Policy Consolidation (PC; Kaplanis, Shanahan & Clopath, 2019, ICML, arXiv:1902.00255).

PC is natively a PPO variant. The visible policy pi_1 is connected to a cascade of hidden policies pi_2..pi_N that
consolidate it at increasingly long timescales. Reimplemented in PyTorch from the paper's eqs. 7-9 and the authors' code
(ChristosKap/policy_consolidation, commit 8e3710c, ``tc.py`` / ``run_single.py``; TF1 + OpenAI baselines, no license,
consulted only). The loss minimised at each minibatch is
    - E[ (pi_1 / pi_1^old) A ]                                         (unclipped: ``full_kl=True`` in tc.py)
    + sum_{k=1..N} beta omega^{k-1} KL(pi_k || pi_k^old)               (eq. 8, ``kl_betas = beta * omega**k``)
    + omega_12 KL(pi_1 || pi_2^old)
    + sum_{k=2..N} [ omega KL(pi_k || pi_{k-1}^old) + KL(pi_k || pi_{k+1}^old) ]    (eq. 9; no k+1 term for k = N)
plus the critic and entropy terms of the shared PPO. KL(p || q) puts the current policy first (``reverse_kl=False``,
``cross_kls=['new','new']``). The "old" policies are the N policies' distributions recorded with the rollout (tc.py's
``pdparams``), so no gradient flows between policies. Defaults are the paper's: N = 8 (visible + 7 hidden,
``cascade_depth=8``), omega = 4 (``mesh_factor``), omega_12 = 1 (``flow_factor``), beta = 0.5 (``kl_beta``); policy k
(0-based) has its own Adam at lr * omega^{-k} (``lr_decay``) and its own gradient clipping, and the hidden policies start
as copies of the visible one (``var_init='equal'``). Unlike tc.py, which adds ``entropy * ent_coef`` (a sign error,
harmless there because ent_coef = 0), the entropy bonus has the usual sign and the shared coefficient.

PC replaces PPO's clipped objective with the fixed-KL one, so ``KLPPO`` (N = 1: the visible policy alone with its beta
KL penalty, no cascade) is the control that separates the change of PPO variant from consolidation.

PC needs no task boundaries. Here the visible policy's Adam is recreated each task, like every method's, while the hidden
policies and their optimisers persist across tasks. Inference uses the visible policy only.
"""

from __future__ import annotations

import copy

import torch
import torch.nn.functional as F

from purl.frozenlake.core.methods.crl_baselines.base import (
    ContinualMethod,
    n_params,
)
from purl.frozenlake.core.methods.crl_baselines.trainer import (
    RolloutBatch,
    StepContext,
)


def kl_categorical(logp: torch.Tensor, logq: torch.Tensor) -> torch.Tensor:
    """mean over states of KL(p || q) for log-probabilities [B, A]."""
    return (logp.exp() * (logp - logq)).sum(-1).mean()


class PolicyConsolidation(ContinualMethod):
    name = "pc"

    def __init__(self, cfg, run, actor):
        super().__init__(cfg, run, actor)
        self.n_policies = int(cfg.get("n_policies", 8))
        self.omega = float(cfg.get("omega", 4.0))
        self.omega12 = float(cfg.get("omega12", 1.0))
        self.beta = float(cfg.get("beta", 0.5))
        self.betas = [self.beta * self.omega ** k for k in range(self.n_policies)]
        self.hidden = [copy.deepcopy(actor) for _ in range(self.n_policies - 1)]
        self.hidden_opts = [torch.optim.Adam(h.parameters(), lr=1.0) for h in self.hidden]  # lr set per task
        self.max_grad_norm = 0.5
        self._old_logp: torch.Tensor | None = None  # [N, T, A] log-probabilities recorded with the rollout

    def train_task(self, j, make_envs, critic0, cfg_first, cfg_later, curve_cb=None) -> dict:
        cfg = self.task_ppo_config(j, cfg_first, cfg_later)
        for k, opt in enumerate(self.hidden_opts, start=1):
            for group in opt.param_groups:
                group["lr"] = cfg.lr * self.omega ** (-k)
        self.max_grad_norm = cfg.max_grad_norm
        return super().train_task(j, make_envs, critic0, cfg_first, cfg_later, curve_cb)

    def on_rollout(self, batch: RolloutBatch) -> None:
        obs = torch.as_tensor(batch.obs)
        with torch.no_grad():
            logits = [torch.as_tensor(batch.logits)] + [h(obs) for h in self.hidden]
        self._old_logp = torch.stack([F.log_softmax(x, dim=-1) for x in logits])

    def policy_loss(self, ctx: StepContext) -> torch.Tensor:
        ratio = torch.exp(ctx.new_logp - ctx.old_logp)
        return -(ctx.adv * ratio).mean()

    def extra_loss(self, ctx: StepContext) -> torch.Tensor | None:
        old = self._old_logp[:, torch.as_tensor(ctx.mb_idx)]
        cur = [F.log_softmax(ctx.logits, dim=-1)] + [F.log_softmax(h(ctx.obs), dim=-1) for h in self.hidden]
        N = self.n_policies
        loss = sum(self.betas[k] * kl_categorical(cur[k], old[k]) for k in range(N))
        if N > 1:
            loss = loss + self.omega12 * kl_categorical(cur[0], old[1])
            for k in range(1, N):
                loss = loss + self.omega * kl_categorical(cur[k], old[k - 1])
                if k < N - 1:
                    loss = loss + kl_categorical(cur[k], old[k + 1])
        return loss

    def after_step(self, ctx: StepContext) -> None:
        for h, opt in zip(self.hidden, self.hidden_opts):
            torch.nn.utils.clip_grad_norm_(list(h.parameters()), self.max_grad_norm)
            opt.step()
            opt.zero_grad(set_to_none=True)

    def state_dict(self) -> dict:
        return {**super().state_dict(), "hidden": [h.state_dict() for h in self.hidden],
                "hidden_opts": [o.state_dict() for o in self.hidden_opts]}

    def load_state_dict(self, state: dict, critic_template=None) -> None:
        super().load_state_dict(state, critic_template)
        for h, s in zip(self.hidden, state["hidden"]):
            h.load_state_dict(s)
        for o, s in zip(self.hidden_opts, state["hidden_opts"]):
            o.load_state_dict(s)

    def storage(self) -> dict:
        base = super().storage()
        return {**base, "stored_params": base["stored_params"] + n_params(*self.hidden)}


class KLPPO(PolicyConsolidation):
    """Control for PC: the fixed-KL PPO objective of PC's visible policy, without the cascade (N = 1)."""

    name = "klppo"

    def __init__(self, cfg, run, actor):
        super().__init__({**cfg, "n_policies": 1}, run, actor)
