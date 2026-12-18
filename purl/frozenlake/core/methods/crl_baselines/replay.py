"""CLEAR (Rolnick et al., 2019, NeurIPS, "Experience Replay for Continual Learning") and its replay-only ablation (ER).

CLEAR trains on a 50/50 mixture of new experience and experience replayed from a reservoir buffer over all tasks. Replay
is off-policy, so it is corrected with V-trace (Espeholt et al., 2018), and two behavioural-cloning terms on the replayed
data keep the policy and value close to what they were when the data was recorded:
    policy cloning  KL(mu(. | s) || pi_theta(. | s))   weight 0.01
    value cloning   (V_theta(s) - V_replay(s))^2         weight 0.005
No official code exists; the losses, weights and reservoir follow the reimplementation in AGI-Labs/continual_rl
(``continual_rl/policies/clear``, MIT, commit f2754bb). V-trace is torchbeast's (``vtrace.py``, vendored).

Adaptation to this project's PPO (documented deviation): CLEAR's learner is IMPALA, which applies V-trace to new and
replayed data alike. Here new data keeps the shared PPO update (as Continual World kept SAC for every method), and every
PPO minibatch gets an equal-size batch of replayed segments (``replay_fraction`` 0.5: 1:1 per gradient step, as CLEAR's
50/50). The replay loss is the IMPALA actor-critic loss: -log pi(a | s) * rho_clip * (r + gamma v_{s+1} - V(s)) and
vf_coef * (v_s - V(s))^2, with V-trace targets recomputed under no_grad from the current policy and critic at every
step. Entropy regularisation stays on new data only. Replay needs a value function of old tasks under the current
policy, and value cloning needs the old values, so ER and CLEAR keep one critic across tasks
(``critic_protocol = "persistent"``; the task id is a critic input), unlike the shared protocol's fresh critic per task.

``ExperienceReplay`` (ER) is the same with both cloning weights 0: the CLEAR paper's "replay without behavioural
cloning" ablation, i.e. the algorithmically valid way for an on-policy learner to reuse old trajectories.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F

from purl.frozenlake.core.methods.crl_baselines import vtrace
from purl.frozenlake.core.methods.crl_baselines.base import (
    ContinualMethod,
    private_rng,
)
from purl.frozenlake.core.methods.crl_baselines.memory import (
    SegmentReservoir,
)
from purl.frozenlake.core.methods.crl_baselines.trainer import (
    RolloutBatch,
    StepContext,
)

TAG_RESERVOIR = 11


def replay_loss(actor: torch.nn.Module, critic: torch.nn.Module, seg: dict[str, torch.Tensor], gamma: float,
                vf_coef: float, policy_cloning: float, value_cloning: float) -> tuple[torch.Tensor, dict]:
    """IMPALA/V-trace actor-critic loss on replayed segments [B, L], plus CLEAR's cloning terms."""
    B, L = seg["actions"].shape
    logits = actor(seg["obs"].reshape(B * L, -1)).reshape(B, L, -1)
    values = critic(seg["obs"].reshape(B * L, -1)).reshape(B, L)
    with torch.no_grad():
        bootstrap = critic(seg["boot_obs"]).squeeze(-1)
    tm = lambda x: x.transpose(0, 1)  # noqa: E731  time-major [L, B, ...] as vtrace expects
    returns = vtrace.from_logits(
        behavior_policy_logits=tm(seg["logits"]), target_policy_logits=tm(logits.detach()), actions=tm(seg["actions"]),
        discounts=tm(gamma * (1.0 - seg["dones"])), rewards=tm(seg["rewards"]), values=tm(values.detach()),
        bootstrap_value=bootstrap,
    )
    log_pi = F.log_softmax(logits, dim=-1)
    log_pi_a = log_pi.gather(-1, seg["actions"].unsqueeze(-1)).squeeze(-1)
    pg_loss = -(log_pi_a * tm(returns.pg_advantages)).mean()
    v_loss = ((tm(returns.vs) - values) ** 2).mean()
    loss = pg_loss + vf_coef * v_loss
    info = {"replay_pg_loss": float(pg_loss), "replay_v_loss": float(v_loss)}
    if policy_cloning > 0.0 or value_cloning > 0.0:
        log_mu = F.log_softmax(seg["logits"], dim=-1)
        kl = (log_mu.exp() * (log_mu - log_pi)).sum(-1).mean()  # KL(mu || pi), mu fixed
        vc = ((values - seg["values"]) ** 2).mean()
        loss = loss + policy_cloning * kl + value_cloning * vc
        info.update(policy_cloning_kl=float(kl), value_cloning_mse=float(vc))
    return loss, info


class ExperienceReplay(ContinualMethod):
    name = "er"
    critic_protocol = "persistent"
    default_policy_cloning = 0.0
    default_value_cloning = 0.0

    def __init__(self, cfg, run, actor):
        super().__init__(cfg, run, actor)
        self.segment_length = int(cfg.get("segment_length", 64))
        self.replay_fraction = float(cfg.get("replay_fraction", 0.5))
        if not 0.0 < self.replay_fraction < 1.0:
            raise ValueError("replay_fraction must lie in (0, 1).")
        multiplier = float(cfg.get("cloning_multiplier", 1.0))
        self.policy_cloning = multiplier * float(cfg.get("policy_cloning", self.default_policy_cloning))
        self.value_cloning = multiplier * float(cfg.get("value_cloning", self.default_value_cloning))
        obs_dim = actor[0].in_features
        n_actions = actor[-1].out_features
        self.reservoir = SegmentReservoir(int(cfg.get("buffer_transitions", 50000)), self.segment_length, obs_dim,
                                          n_actions, private_rng(run.seed, TAG_RESERVOIR))
        self.last_info: dict = {}

    def replay_segments(self, minibatch_size: int) -> int:
        replay_samples = minibatch_size * self.replay_fraction / (1.0 - self.replay_fraction)
        return max(1, round(replay_samples / self.segment_length))

    def on_rollout(self, batch: RolloutBatch) -> None:
        self.reservoir.add_rollout(batch, task=self.current_task)

    def extra_loss(self, ctx: StepContext) -> torch.Tensor | None:
        n_seg = self.replay_segments(ctx.cfg.minibatch_size)
        if self.reservoir.size < n_seg:
            return None
        seg = self.reservoir.sample(n_seg)
        loss, self.last_info = replay_loss(ctx.actor, ctx.critic, seg, ctx.cfg.gamma, ctx.cfg.vf_coef,
                                           self.policy_cloning, self.value_cloning)
        self.replayed_samples += int(seg["actions"].numel())
        return loss

    def state_dict(self) -> dict:
        return {**super().state_dict(), "reservoir": self.reservoir.state_dict()}

    def load_state_dict(self, state: dict, critic_template=None) -> None:
        super().load_state_dict(state, critic_template)
        self.reservoir.load_state_dict(state["reservoir"])

    def storage(self) -> dict:
        base = super().storage()
        critic = 0 if self.critic is None else sum(p.numel() for p in self.critic.parameters())
        return {**base, "stored_params": base["stored_params"] + critic,
                "memory_transitions": int(self.reservoir.size * self.reservoir.L),
                "memory_bytes": self.reservoir.nbytes(), "memory_by_task": self.reservoir.task_counts()}


class CLEAR(ExperienceReplay):
    name = "clear"
    default_policy_cloning = 0.01
    default_value_cloning = 0.005
