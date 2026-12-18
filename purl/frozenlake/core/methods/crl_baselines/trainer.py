"""PPO with continual-learning hooks: a discrete-action copy of ``purl.shared.ppo_utils.ppo_train``.

``ppo_train`` has no extension points (``ewc_ppo`` and ``distillation_ppo`` each fork its loop). This copy keeps the loop
operation for operation (seeding, rollout, GAE, advantage normalisation, minibatch order, loss, joint gradient clipping,
periodic greedy evaluation) and calls a ``TrainHooks`` object at fixed points:

- ``actor_parameters`` / ``param_groups``: what Adam optimises (default: the actor's then the critic's parameters).
- ``acting_module``: the policy that acts in the environment and is evaluated (default: the actor).
- ``on_rollout``: the finished rollout, after GAE (replay and episodic memories store from here).
- ``policy_loss``: the actor objective (default: PPO's clipped surrogate).
- ``extra_loss``: a term added to the PPO loss before the single backward pass (regularisers, distillation, replay).
- ``transform_gradients``: called after ``backward`` and before clipping (gradient projection, masks).
- ``after_step``: called after the optimiser step (path integrals, auxiliary optimisers).

With the default hooks the trainer is bit-identical to ``ppo_train`` (no PGD, no early stopping), and with the EWC hook it
is bit-identical to ``ewc_ppo_train`` (``tests/test_crl_trainer_unittest.py``). The networks are trained in place.
Hooks must not draw from the global ``random`` / ``numpy`` / ``torch`` generators inside the loop: the minibatch
shuffles and the action samples use them, so any extra draw changes the whole run.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Any, Callable

import gymnasium as gym
import numpy as np
import torch
import torch.nn.functional as F

from purl.shared.ppo_utils import PPOConfig, _is_early_stop_enabled, evaluate_with_success, set_seed


@dataclass
class RolloutBatch:
    """One finished rollout. Arrays are numpy (as PPO stored them); ``adv`` is the normalised advantage tensor."""

    obs: np.ndarray  # [T, obs_dim] float32
    actions: np.ndarray  # [T] int64
    logp: np.ndarray  # [T] behaviour log-probabilities
    logits: np.ndarray  # [T, A] behaviour logits
    rewards: np.ndarray  # [T] training (shaped) rewards
    dones: np.ndarray  # [T] terminated or truncated, as GAE treats them
    values: np.ndarray  # [T] critic values at collection
    raw_advantages: np.ndarray  # [T] GAE advantages before normalisation
    adv: torch.Tensor  # [T] normalised advantages (what PPO trains on)
    returns: np.ndarray  # [T] GAE value targets
    last_obs: np.ndarray  # observation after the last step (the bootstrap state)
    last_value: float
    global_step: int


@dataclass
class StepContext:
    """Everything a hook may need at one minibatch step."""

    mb_idx: np.ndarray
    obs: torch.Tensor
    actions: torch.Tensor
    old_logp: torch.Tensor
    adv: torch.Tensor
    returns: torch.Tensor
    logits: torch.Tensor  # actor logits on obs (with grad)
    dist: torch.distributions.Categorical
    new_logp: torch.Tensor
    entropy: torch.Tensor
    actor: torch.nn.Module
    critic: torch.nn.Module
    actor_params: list[torch.Tensor]
    critic_params: list[torch.Tensor]
    cfg: PPOConfig
    rollout: RolloutBatch
    global_step: int


class TrainHooks:
    """No-op hooks: plain PPO."""

    def actor_parameters(self, actor: torch.nn.Module) -> list[torch.Tensor]:
        return list(actor.parameters())

    def param_groups(self, actor_params: list[torch.Tensor], critic_params: list[torch.Tensor],
                     cfg: PPOConfig) -> list[dict]:
        return [{"params": actor_params, "lr": cfg.lr}, {"params": critic_params, "lr": cfg.lr}]

    def acting_module(self, actor: torch.nn.Module) -> torch.nn.Module:
        return actor

    def on_rollout(self, batch: RolloutBatch) -> None:
        pass

    def policy_loss(self, ctx: StepContext) -> torch.Tensor:
        ratio = torch.exp(ctx.new_logp - ctx.old_logp)
        pg_loss1 = -ctx.adv * ratio
        pg_loss2 = -ctx.adv * torch.clamp(ratio, 1.0 - ctx.cfg.clip_coef, 1.0 + ctx.cfg.clip_coef)
        return torch.max(pg_loss1, pg_loss2).mean()

    def extra_loss(self, ctx: StepContext) -> torch.Tensor | None:
        return None

    def transform_gradients(self, ctx: StepContext) -> None:
        pass

    def after_step(self, ctx: StepContext) -> None:
        pass


@dataclass
class TrainStats:
    interactions: int
    gradient_steps: int
    seconds: float
    states: np.ndarray  # every state visited, in order (as ppo_train's training_data["states"])
    final_eval: dict = field(default_factory=dict)


def continual_ppo_train(
    env: gym.Env,
    cfg: PPOConfig,
    actor: torch.nn.Module,
    critic: torch.nn.Module,
    hooks: TrainHooks | None = None,
    early_stop_eval_env: gym.Env | None = None,
    curve_callback: Callable[[int], Any] | None = None,
) -> TrainStats:
    """Train ``actor`` and ``critic`` in place with PPO on ``env``; see the module docstring for the hooks.

    ``curve_callback(global_step)`` runs at every periodic evaluation (every 10 rollouts), after it.
    """
    hooks = hooks or TrainHooks()
    if _is_early_stop_enabled(cfg):
        raise ValueError("continual_ppo_train does not implement early stopping; train for the full budget.")
    if not isinstance(env.action_space, gym.spaces.Discrete):
        raise ValueError("continual_ppo_train supports discrete actions only.")
    set_seed(env, cfg.seed)
    obs_dim = env.observation_space.shape[0]  # type: ignore[index]
    device = torch.device(cfg.device)
    actor.to(device)
    critic.to(device)
    actor_params = hooks.actor_parameters(actor)
    critic_params = list(critic.parameters())
    optimizer = torch.optim.Adam(hooks.param_groups(actor_params, critic_params, cfg))
    acting = hooks.acting_module(actor)
    eval_env = early_stop_eval_env if early_stop_eval_env is not None else env

    obs, _ = env.reset(seed=cfg.seed)
    global_step = 0
    gradient_steps = 0
    start_time = time.time()
    states: list[np.ndarray] = []

    while global_step < cfg.total_timesteps:
        obs_buf = np.zeros((cfg.rollout_steps, obs_dim), dtype=np.float32)
        act_buf = np.zeros((cfg.rollout_steps,), dtype=np.int64)
        logp_buf = np.zeros((cfg.rollout_steps,), dtype=np.float32)
        rew_buf = np.zeros((cfg.rollout_steps,), dtype=np.float32)
        done_buf = np.zeros((cfg.rollout_steps,), dtype=np.float32)
        val_buf = np.zeros((cfg.rollout_steps,), dtype=np.float32)
        logits_buf = np.zeros((cfg.rollout_steps, int(env.action_space.n)), dtype=np.float32)  # type: ignore[attr-defined]

        for t in range(cfg.rollout_steps):
            obs_buf[t] = obs
            obs_t = torch.tensor(obs, dtype=torch.float32, device=device).unsqueeze(0)
            with torch.no_grad():
                value = critic(obs_t).squeeze(-1)
                logits = acting(obs_t)
                dist = torch.distributions.Categorical(logits=logits)
                action = dist.sample()
                logp = dist.log_prob(action)
                act = int(action.item())

            next_obs, reward, terminated, truncated, info = env.step(act)
            done = terminated or truncated
            states.append(obs.copy())

            act_buf[t] = act
            logp_buf[t] = float(logp.item())
            rew_buf[t] = float(reward)
            done_buf[t] = float(done)
            val_buf[t] = float(value.item())
            logits_buf[t] = logits[0].cpu().numpy()

            obs = next_obs
            global_step += 1
            if done:
                obs, _ = env.reset()

            if global_step >= cfg.total_timesteps:
                obs_buf = obs_buf[:t + 1]
                act_buf = act_buf[:t + 1]
                logp_buf = logp_buf[:t + 1]
                rew_buf = rew_buf[:t + 1]
                done_buf = done_buf[:t + 1]
                val_buf = val_buf[:t + 1]
                logits_buf = logits_buf[:t + 1]
                break

        with torch.no_grad():
            last_val = critic(torch.tensor(obs, dtype=torch.float32, device=device).unsqueeze(0)).item()

        # GAE, exactly as ppo_train (numpy float32 scalars; do not vectorise).
        T = len(rew_buf)
        adv_buf = np.zeros_like(rew_buf)
        last_gae = 0.0
        for t in reversed(range(T)):
            next_nonterminal = 1.0 - done_buf[t]
            next_value = last_val if t == T - 1 else val_buf[t + 1]
            delta = rew_buf[t] + cfg.gamma * next_value * next_nonterminal - val_buf[t]
            last_gae = delta + cfg.gamma * cfg.gae_lambda * next_nonterminal * last_gae
            adv_buf[t] = last_gae
        ret_buf = adv_buf + val_buf

        adv_t = torch.tensor(adv_buf, dtype=torch.float32, device=device)
        adv_t = (adv_t - adv_t.mean()) / (adv_t.std(unbiased=False) + 1e-8)

        obs_t = torch.tensor(obs_buf, dtype=torch.float32, device=device)
        act_t = torch.tensor(act_buf, dtype=torch.int64, device=device)
        old_logp_t = torch.tensor(logp_buf, dtype=torch.float32, device=device)
        ret_t = torch.tensor(ret_buf, dtype=torch.float32, device=device)

        rollout = RolloutBatch(obs=obs_buf, actions=act_buf, logp=logp_buf, logits=logits_buf, rewards=rew_buf,
                               dones=done_buf, values=val_buf, raw_advantages=adv_buf, adv=adv_t, returns=ret_buf,
                               last_obs=np.asarray(obs, dtype=np.float32).copy(), last_value=float(last_val),
                               global_step=global_step)
        hooks.on_rollout(rollout)

        batch_size = T
        idxs = np.arange(batch_size)
        for _ in range(cfg.update_epochs):
            np.random.shuffle(idxs)
            for start in range(0, batch_size, cfg.minibatch_size):
                end = start + cfg.minibatch_size
                mb_idx = idxs[start:end]
                mb_obs = obs_t[mb_idx]
                mb_act = act_t[mb_idx]
                mb_old_logp = old_logp_t[mb_idx]
                mb_adv = adv_t[mb_idx]
                mb_ret = ret_t[mb_idx]

                logits = actor(mb_obs)
                dist = torch.distributions.Categorical(logits=logits)
                new_logp = dist.log_prob(mb_act)
                entropy = dist.entropy().mean()

                ctx = StepContext(mb_idx=mb_idx, obs=mb_obs, actions=mb_act, old_logp=mb_old_logp, adv=mb_adv,
                                  returns=mb_ret, logits=logits, dist=dist, new_logp=new_logp, entropy=entropy,
                                  actor=actor, critic=critic, actor_params=actor_params, critic_params=critic_params,
                                  cfg=cfg, rollout=rollout, global_step=global_step)
                pg_loss = hooks.policy_loss(ctx)

                v = critic(mb_obs).squeeze(-1)
                v_loss = F.mse_loss(v, mb_ret)

                loss = pg_loss + cfg.vf_coef * v_loss - cfg.ent_coef * entropy
                extra = hooks.extra_loss(ctx)
                if extra is not None:
                    loss = loss + extra

                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                hooks.transform_gradients(ctx)
                torch.nn.utils.clip_grad_norm_(actor_params + critic_params, cfg.max_grad_norm)
                optimizer.step()
                hooks.after_step(ctx)
                gradient_steps += 1

        if global_step % (10 * cfg.rollout_steps) < cfg.rollout_steps:
            mean_r, std_r, failure_rate, success_rate = evaluate_with_success(
                env=eval_env, actor=acting, device=device, episodes=cfg.eval_episodes, gamma=cfg.eval_gamma,
                deterministic=True,
            )  # type: ignore[arg-type]
            if eval_env is env:
                obs, _ = env.reset()
            print(f"Steps={global_step} | meanR={mean_r:.1f} +/- {std_r:.1f} | elapsed={time.time() - start_time:.1f}s"
                  f" | failure_rate={failure_rate:.2f} | success_rate={success_rate:.2f}", flush=True)
            if curve_callback is not None:
                curve_callback(global_step)

    final_eval: dict = {}
    if cfg.eval_episodes is not None and cfg.eval_episodes > 0:
        mean_r, std_r, failure_rate, success_rate = evaluate_with_success(
            env=eval_env, actor=acting, device=device, episodes=cfg.eval_episodes, gamma=cfg.eval_gamma,
            deterministic=True,
        )  # type: ignore[arg-type]
        final_eval = {"mean_reward": mean_r, "std_reward": std_r, "failure_rate": failure_rate,
                      "success_rate": success_rate}
        print(f"Final evaluation over {cfg.eval_episodes} episodes: mean_reward={mean_r:.2f} +/- {std_r:.2f}"
              f" | failure_rate={failure_rate:.2f} | success_rate={success_rate:.2f}", flush=True)

    env.close()
    if early_stop_eval_env is not None and early_stop_eval_env is not env:
        early_stop_eval_env.close()
    return TrainStats(interactions=global_step, gradient_steps=gradient_steps, seconds=time.time() - start_time,
                      states=np.array(states), final_eval=final_eval)
