"""Progress & Compress (P&C; Schwarz et al., 2018, ICML, arXiv:1805.06370) on the project's PPO.

Two networks: the knowledge base (KB, the shared 3-128-128-4 actor that is evaluated on every task) and an active column
(AC) with lateral adaptors from the KB. Per task:
- Progress: the AC is re-initialised and trained by PPO on the task; the KB is frozen and feeds the AC through the
  adaptors h_i = relu(W_i h_{i-1} + alpha_i * U_i relu(V_i h_{i-1}^KB + c_i) + b_i) (paper eq. in Sec. 2; the alpha
  scale is the paper's, which AGI-Labs/continual_rl's adaptor omits; adaptor modules from ``progressive.MLPAdapter``).
- Compress: the AC is frozen and keeps acting in the task environment; the KB is distilled from it on states from the
  task's buffer, minimising KL(pi_AC || pi_KB) + (lambda / 2) || theta_KB - theta_KB* ||^2_{gamma F*} (online EWC).
- After compress: F*_k = gamma F*_{k-1} + F_k, with F_k the KB's Fisher diagonal on the task's states (the same sampled
  estimator as the EWC baseline), normalised per tensor by its norm, and theta_KB* <- theta_KB.
No official code exists. The structure follows continual_rl's reimplementation (``continual_rl/policies/
progress_and_compress``, MIT, commit f2754bb): AC reset at every task boundary, KL direction KL(AC || KB) (its
``KLDivLoss(log_softmax(KB), softmax(AC))``), KB distilled on states sampled from the task's buffer, online EWC with
gamma = 0.99 (``OnlineEWCPolicyConfig.online_gamma``) and "full" Fisher normalisation, and progress taking the first half
of a task's steps with data collection continuing during compress ("the paper references rewards collected during the
compress phase"). Both phases consume environment steps: progress_fraction (0.5) of the 1M-step task budget for
progress, the rest for compress. Each compress rollout of ``rollout_steps`` states is followed by as many KB gradient
steps as PPO takes per rollout (update_epochs * rollout_steps / minibatch_size). The AC is freshly initialised each
task, so it trains with the first task's PPO settings (``ppo_first``); the KB's distillation uses ``compress_lr``.
"""

from __future__ import annotations

import time

import numpy as np
import torch
import torch.nn.functional as F

from purl.frozenlake.core.methods.crl_baselines.base import (
    ContinualMethod,
    build_isolated,
    derived_seed,
    n_params,
    private_rng,
)
from purl.frozenlake.core.methods.crl_baselines.progressive import (
    PNNColumn,
)
from purl.frozenlake.core.methods.crl_baselines.trainer import (
    continual_ppo_train,
)
from purl.shared.ewc_ppo import compute_ewc_state

TAG_ACTIVE_COLUMN = 41
TAG_COMPRESS_ACTIONS = 42
TAG_COMPRESS_BATCHES = 43
COMPRESS_SEED_OFFSET = 700


class ActiveColumnView(torch.nn.Module):
    """Active-column logits, reading the frozen knowledge base's hidden activations through the adaptors."""

    def __init__(self, kb: torch.nn.Sequential, ac: PNNColumn):
        super().__init__()
        self.kb, self.ac = kb, ac

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        with torch.no_grad():
            h1 = F.relu(self.kb[0](x))
            h2 = F.relu(self.kb[2](h1))
        return self.ac(x, [h1], [h2])[2]


class ProgressCompress(ContinualMethod):
    name = "pnc"

    def __init__(self, cfg, run, actor):
        super().__init__(cfg, run, actor)
        self.progress_fraction = float(cfg.get("progress_fraction", 0.5))
        self.ewc_lambda = float(cfg["ewc_lambda"])
        self.ewc_gamma = float(cfg.get("ewc_gamma", 0.99))
        self.compress_lr = float(cfg.get("compress_lr", 3e-4))
        self.fisher_sample_size = int(cfg.get("fisher_sample_size", 10000))
        self.fisher_star: dict[str, torch.Tensor] | None = None
        self.anchor: dict[str, torch.Tensor] | None = None
        self.ac: PNNColumn | None = None
        self.compress_kl: list[float] = []

    def _new_active_column(self, j: int) -> PNNColumn:
        d_in, h, a = self.actor[0].in_features, self.actor[0].out_features, self.actor[-1].out_features

        def build() -> PNNColumn:
            return PNNColumn([torch.nn.Linear(d_in, h), torch.nn.Linear(h, h), torch.nn.Linear(h, a)], 1)

        return build_isolated(derived_seed(self.run.seed, j, TAG_ACTIVE_COLUMN), build)  # type: ignore[return-value]

    def actor_parameters(self, actor: torch.nn.Module) -> list[torch.Tensor]:
        return self.ac.ordered_parameters()  # progress trains the active column only

    def online_ewc_penalty(self) -> torch.Tensor:
        return (self.ewc_lambda / 2.0) * sum(
            (self.ewc_gamma * self.fisher_star[n] * (p - self.anchor[n]) ** 2).sum()
            for n, p in self.actor.named_parameters())

    def train_task(self, j, make_envs, critic0, cfg_first, cfg_later, curve_cb=None) -> dict:
        self.before_task(j)
        cfg = cfg_first  # the active column is freshly initialised
        self.critic = self.critic_for_task(j, critic0)  # critic0 unless critic_protocol = persistent
        self.ac = self._new_active_column(j)
        view = ActiveColumnView(self.actor, self.ac)
        n_progress = int(round(self.progress_fraction * cfg.total_timesteps))
        n_compress = cfg.total_timesteps - n_progress
        train_env, eval_env = make_envs()
        s1 = continual_ppo_train(train_env, self.config_with(cfg, total_timesteps=n_progress), view, self.critic,
                                 hooks=self, early_stop_eval_env=eval_env, curve_callback=curve_cb)
        compress_env, unused_eval_env = make_envs()
        unused_eval_env.close()
        states, kb_steps, seconds = self._compress(j, compress_env, cfg, view, n_compress, s1.states, n_progress,
                                                   curve_cb)
        self._consolidate(j, states)
        return {"interactions": s1.interactions + n_compress, "gradient_steps": s1.gradient_steps + kb_steps,
                "ppo_seconds": s1.seconds + seconds,
                "phases": [{"name": "progress", "steps": s1.interactions},
                           {"name": "compress", "steps": n_compress, "kb_gradient_steps": kb_steps,
                            "final_kl": self.compress_kl[-1] if self.compress_kl else None}]}

    def _compress(self, j, env, cfg, view, steps, progress_states, step_offset, curve_cb):
        t0 = time.time()
        gen = torch.Generator().manual_seed(derived_seed(self.run.seed, j, TAG_COMPRESS_ACTIONS))
        rng = private_rng(self.run.seed, j, TAG_COMPRESS_BATCHES)
        opt = torch.optim.Adam(self.actor.parameters(), lr=self.compress_lr)
        buffer = [np.asarray(progress_states, dtype=np.float32)]
        obs, _ = env.reset(seed=cfg.seed + COMPRESS_SEED_OFFSET)
        collected, kb_steps, rollouts = 0, 0, 0
        while collected < steps:
            n = min(cfg.rollout_steps, steps - collected)
            new = np.zeros((n, len(obs)), dtype=np.float32)
            for t in range(n):
                new[t] = obs
                with torch.no_grad():
                    probs = torch.softmax(view(torch.as_tensor(obs, dtype=torch.float32).unsqueeze(0)), -1)
                action = int(torch.multinomial(probs[0], 1, generator=gen).item())
                obs, _, terminated, truncated, _ = env.step(action)
                if terminated or truncated:
                    obs, _ = env.reset()
            collected += n
            rollouts += 1
            buffer.append(new)
            states = np.concatenate(buffer)
            for _ in range(cfg.update_epochs * max(1, n // cfg.minibatch_size)):
                idx = rng.choice(len(states), size=cfg.minibatch_size, replace=len(states) < cfg.minibatch_size)
                x = torch.as_tensor(states[idx])
                with torch.no_grad():
                    log_ac = F.log_softmax(view(x), dim=-1)
                log_kb = F.log_softmax(self.actor(x), dim=-1)
                kl = (log_ac.exp() * (log_ac - log_kb)).sum(-1).mean()  # KL(AC || KB)
                loss = kl if self.fisher_star is None else kl + self.online_ewc_penalty()
                opt.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(list(self.actor.parameters()), cfg.max_grad_norm)
                opt.step()
                kb_steps += 1
            self.compress_kl.append(float(kl))
            if curve_cb is not None and (step_offset + collected) % (10 * cfg.rollout_steps) < cfg.rollout_steps:
                curve_cb(step_offset + collected)
        env.close()
        self.extra_gradient_steps += kb_steps
        return np.concatenate(buffer), kb_steps, time.time() - t0

    def _consolidate(self, j: int, states: np.ndarray) -> None:
        state = compute_ewc_state(self.actor, states, fisher_sample_size=self.fisher_sample_size,
                                  seed=1000 * self.run.seed + j)
        new = state.fisher_actor
        if self.fisher_star is None:
            fisher = dict(new)
        else:
            fisher = {n: self.ewc_gamma * self.fisher_star[n] + new[n] for n in new}
        self.fisher_star = {n: f / torch.norm(f).clamp_min(1e-12) for n, f in fisher.items()}  # continual_rl "full" normalisation
        self.anchor = {n: p.detach().clone() for n, p in self.actor.named_parameters()}

    def state_dict(self) -> dict:
        return {**super().state_dict(), "fisher_star": self.fisher_star, "anchor": self.anchor,
                "active_column": None if self.ac is None else self.ac.state_dict()}

    def load_state_dict(self, state: dict, critic_template=None) -> None:
        super().load_state_dict(state, critic_template)
        self.fisher_star, self.anchor = state["fisher_star"], state["anchor"]
        if state["active_column"] is not None:
            self.ac = self._new_active_column(int(state["current_task"]))
            self.ac.load_state_dict(state["active_column"])

    def storage(self) -> dict:
        base = super().storage()
        ac = 0 if self.ac is None else n_params(self.ac)
        return {**base, "stored_params": base["stored_params"] + ac + 2 * base["inference_params"]}
