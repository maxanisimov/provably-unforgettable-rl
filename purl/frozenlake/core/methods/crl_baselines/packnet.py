"""PackNet (Mallya & Lazebnik, 2018, CVPR) with Continual World's RL schedule.

Reimplemented following awarelab/continual_world ``continualworld/methods/packnet.py`` (commit 73f63bb; no license, so
consulted rather than copied; Avalanche's MIT ``models/packnet.py`` is the licensed cross-reference):
- Every kernel (Linear weight, including the output layer's) has an owner map; all weights start owned by task 0.
- While training task t, only kernel entries owned by t receive gradient; biases train on task 0 only and are frozen
  afterwards (CW ``freeze_biases_and_normalization``).
- After task t (except the last): prune the fraction left / (left + 1) of t's kernel entries with the smallest
  magnitude (left = tasks remaining), zero them and hand them to task t + 1 (CW ``_prune``, threshold rule included),
  then retrain t's remaining entries with a fresh optimiser.
- Inference on task i uses the kernel entries owned by tasks <= i, all others zeroed (CW ``_set_view``), so it needs
  the task identity to select the view (task-aware inference). Earlier tasks' policies are then reproduced exactly.
Gradient masks are applied before the joint gradient clipping. With a fresh Adam per phase, masked entries get zero
gradient throughout, so Adam leaves them exactly unchanged; ``after_step`` additionally restores them, so frozen and
released weights are bitwise constant whatever the optimiser does.

Budget: CW retrains from its replay buffer (``packnet_retrain_steps``, default 0); PackNet itself always retrains after
pruning. PPO needs fresh interactions, so here the retrain phase is ``retrain_fraction`` (10%) of the task's 1M
environment steps and the first phase the rest; the last task is neither pruned nor retrained and trains for the full
budget. Each phase has its own seed. The critic is the task's fresh critic, kept across the two phases.
"""

from __future__ import annotations

import math

import torch
import torch.nn.functional as F

from purl.frozenlake.core.methods.crl_baselines.base import (
    ContinualMethod,
)
from purl.frozenlake.core.methods.crl_baselines.trainer import (
    StepContext,
    continual_ppo_train,
)

RETRAIN_SEED_OFFSET = 500


class PackNetView(torch.nn.Module):
    """The actor with the kernel entries owned by tasks <= view kept and all others zeroed."""

    def __init__(self, actor: torch.nn.Sequential, owners: dict[int, torch.Tensor], view: int):
        super().__init__()
        self.actor, self.owners, self.view = actor, owners, view

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        for idx, layer in enumerate(self.actor):
            if isinstance(layer, torch.nn.Linear):
                weight = layer.weight * (self.owners[idx] <= self.view).to(layer.weight.dtype)
                x = F.linear(x, weight, layer.bias)
            else:
                x = layer(x)
        return x


class PackNet(ContinualMethod):
    name = "packnet"
    shared_policy = False
    task_id_required_at_inference = True

    def __init__(self, cfg, run, actor):
        super().__init__(cfg, run, actor)
        self.retrain_fraction = float(cfg.get("retrain_fraction", 0.1))
        self.owners = {i: torch.zeros_like(m.weight, dtype=torch.int64)
                       for i, m in enumerate(actor) if isinstance(m, torch.nn.Linear)}
        self.biases_frozen = False
        self.train_owner = 0  # task whose kernel entries are trainable in the current phase
        self._snapshot: list[torch.Tensor] = []
        self._trainable: list[torch.Tensor] = []

    def _masks(self) -> list[torch.Tensor]:
        """Per actor parameter (in parameters() order): 1 where the current phase may change it."""
        masks = []
        for idx, layer in enumerate(self.actor):
            if isinstance(layer, torch.nn.Linear):
                masks.append((self.owners[idx] == self.train_owner).to(layer.weight.dtype))
                masks.append(torch.full_like(layer.bias, 0.0 if self.biases_frozen else 1.0))
        return masks

    def _start_phase(self) -> None:
        self._trainable = self._masks()
        self._snapshot = [p.detach().clone() for p in self.actor.parameters()]

    def transform_gradients(self, ctx: StepContext) -> None:
        for p, m in zip(ctx.actor_params, self._trainable):
            if p.grad is not None:
                p.grad.mul_(m)

    def after_step(self, ctx: StepContext) -> None:
        with torch.no_grad():
            for p, m, s in zip(ctx.actor_params, self._trainable, self._snapshot):
                p.copy_(torch.where(m.bool(), p, s))

    def prune(self, prune_perc: float, task: int) -> None:
        """CW ``_prune``: zero the smallest-magnitude fraction of task's kernel entries and give them to task + 1."""
        with torch.no_grad():
            for idx, owner in self.owners.items():
                weight = self.actor[idx].weight
                vals = torch.sort(weight[owner == task].abs()).values
                if len(vals) == 0:
                    continue
                threshold = vals[min(int(len(vals) * prune_perc), len(vals) - 1)]
                keep = (weight.abs() > threshold) | (owner != task)
                weight.mul_(keep.to(weight.dtype))
                owner.copy_(owner * keep.long() + (task + 1) * (~keep).long())

    def train_task(self, j, make_envs, critic0, cfg_first, cfg_later, curve_cb=None) -> dict:
        self.before_task(j)
        cfg = self.task_ppo_config(j, cfg_first, cfg_later)
        self.critic = self.critic_for_task(j, critic0)  # critic0 unless critic_protocol = persistent
        last = j == self.run.n_tasks - 1
        retrain_steps = 0 if last else int(round(self.retrain_fraction * cfg.total_timesteps))
        train_steps = cfg.total_timesteps - retrain_steps
        self.train_owner = j
        self._start_phase()
        train_env, eval_env = make_envs()
        s1 = continual_ppo_train(train_env, self.config_with(cfg, total_timesteps=train_steps), self.actor,
                                 self.critic, hooks=self, early_stop_eval_env=eval_env, curve_callback=curve_cb)
        phases = [{"name": "train", "steps": s1.interactions}]
        interactions, gradient_steps, seconds = s1.interactions, s1.gradient_steps, s1.seconds
        if not last:
            if j == 0:
                self.biases_frozen = True
            left = self.run.n_tasks - j - 1
            self.prune(left / (left + 1), j)
            self._start_phase()  # fresh optimiser and masks for retraining t's surviving entries
            train_env, eval_env = make_envs()
            s2 = continual_ppo_train(train_env, self.config_with(cfg, total_timesteps=retrain_steps,
                                                                 seed=cfg.seed + RETRAIN_SEED_OFFSET),
                                     self.actor, self.critic, hooks=self, early_stop_eval_env=eval_env)
            phases.append({"name": "retrain", "steps": s2.interactions})
            interactions += s2.interactions
            gradient_steps += s2.gradient_steps
            seconds += s2.seconds
        return {"interactions": interactions, "gradient_steps": gradient_steps, "ppo_seconds": seconds,
                "phases": phases, "owned_fraction": self.owned_fractions()}

    def owned_fractions(self) -> dict[int, float]:
        total = sum(o.numel() for o in self.owners.values())
        ids = torch.cat([o.flatten() for o in self.owners.values()])
        return {int(t): float((ids == t).sum()) / total for t in ids.unique()}

    def acting_module(self, actor: torch.nn.Module) -> torch.nn.Module:
        return actor  # training view: every entry; entries owned by later tasks are zero

    def policy_for_task(self, i: int, j: int) -> torch.nn.Module:
        return PackNetView(self.actor, self.owners, min(i, j))

    def state_dict(self) -> dict:
        return {**super().state_dict(), "owners": self.owners, "biases_frozen": self.biases_frozen}

    def load_state_dict(self, state: dict, critic_template=None) -> None:
        super().load_state_dict(state, critic_template)
        self.owners = {int(k): v for k, v in state["owners"].items()}
        self.biases_frozen = bool(state["biases_frozen"])

    def storage(self) -> dict:
        base = super().storage()
        bits = math.ceil(math.log2(self.run.n_tasks + 1))
        return {**base, "mask_bits": int(sum(o.numel() for o in self.owners.values()) * bits)}
