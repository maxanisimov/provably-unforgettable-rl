"""LwF, CLEAR, GEM and A-GEM for sequential SB3 PPO (run_discrete_continual_rl.py --algo ppo).

``ContinualPPO`` is SB3 2.9 ``PPO`` whose ``train`` is copied line for line with three hooks per minibatch:
``extra_loss(rollout_data)`` is added to the PPO loss (LwF, CLEAR), ``project_gradient()`` runs after
``loss.backward()`` and before gradient clipping (GEM, A-GEM), and ``policy_loss_fn(advantages, ratio)`` replaces the
clipped surrogate (PC in control_crl_baselines.py). With no hook set it gives bit-identical updates
(``check_equivalence``). All four act from the second task on; on the first task they train exactly as PPO.

- LwF (Li & Hoiem 2016): when task k starts, the actor (policy_net + action_net) is frozen; every minibatch adds
  lambda * sum_{j<k} CE(softmax(f_old(s, j) / T), softmax(f(s, j) / T)) over the minibatch's states s given each
  earlier task's one-hot id (T = 2). No data from earlier tasks.
- CLEAR (Rolnick et al. 2019), adapted to PPO: a reservoir memory of earlier tasks' transitions, each with the
  behaviour policy mu(.|s) and value V(s) recorded at collection. Every PPO minibatch is joined by as many replayed
  transitions (the paper's 50/50 split). On them: an off-policy actor-critic loss with one-step V-trace (the paper's
  V-trace over replayed sequences, truncated to one step because PPO replays single transitions): rho = min(1,
  pi/mu), delta = r + gamma (1 - done) V(s') - V(s), policy loss -rho delta log pi(a|s), value loss vf_coef (V(s) -
  (V(s) + rho delta))^2; plus the paper's behavioural cloning, 0.01 KL(mu || pi) + 0.005 (V(s) - V_rec(s))^2. Rewards
  are the normalised rewards the critic was trained on when the transition was collected.
- GEM (Lopez-Paz & Ranzato 2017): an episodic memory of ``memory_per_task`` transitions from the last rollout of every
  earlier task (states with task id, actions, behaviour log-probabilities, advantages and returns as PPO computed
  them). Each minibatch gradient g is projected onto {g~ : <g~, g_j> >= 0 for every earlier task j}, g_j the gradient
  of that task's PPO loss (clipped surrogate + vf_coef * value loss) on its whole memory, by GEM's dual QP (solved
  exactly by enumerating active sets; at most two constraints here).
- A-GEM (Chaudhry et al. 2019): the same memories; one reference gradient g_ref from ``agem_batch`` transitions drawn
  from all of them, and g -> g - (<g, g_ref> / ||g_ref||^2) g_ref when <g, g_ref> < 0.
Gradients are over all policy parameters (actor and critic, one optimiser in SB3).
"""

from __future__ import annotations

import copy
import itertools

import numpy as np
import torch as th
import torch.nn.functional as F
from gymnasium import spaces
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.utils import explained_variance

PPO_BASELINE_DEFAULTS = {"lwf_lambda": 1.0, "lwf_temperature": 2.0, "clear_memory": 1_000_000,
                         "clear_policy_cloning": 0.01, "clear_value_cloning": 0.005, "gem_memory": 256,
                         "agem_batch": 256}


class ContinualPPO(PPO):
    extra_loss = None
    project_gradient = None
    policy_loss_fn = None

    def train(self) -> None:
        """SB3 2.9 PPO.train, with the extra_loss, project_gradient and policy_loss_fn hooks."""
        self.policy.set_training_mode(True)
        self._update_learning_rate(self.policy.optimizer)
        clip_range = self.clip_range(self._current_progress_remaining)  # type: ignore[operator]
        if self.clip_range_vf is not None:
            clip_range_vf = self.clip_range_vf(self._current_progress_remaining)  # type: ignore[operator]

        entropy_losses = []
        pg_losses, value_losses = [], []
        clip_fractions = []

        continue_training = True
        for epoch in range(self.n_epochs):
            approx_kl_divs = []
            for rollout_data in self.rollout_buffer.get(self.batch_size):
                actions = rollout_data.actions
                if isinstance(self.action_space, spaces.Discrete):
                    actions = rollout_data.actions.long().flatten()

                values, log_prob, entropy = self.policy.evaluate_actions(rollout_data.observations, actions)
                values = values.flatten()
                advantages = rollout_data.advantages
                if self.normalize_advantage and len(advantages) > 1:
                    advantages = (advantages - advantages.mean()) / (advantages.std() + 1e-8)

                ratio = th.exp(log_prob - rollout_data.old_log_prob)

                if self.policy_loss_fn is None:
                    policy_loss_1 = advantages * ratio
                    policy_loss_2 = advantages * th.clamp(ratio, 1 - clip_range, 1 + clip_range)
                    policy_loss = -th.min(policy_loss_1, policy_loss_2).mean()
                else:
                    policy_loss = self.policy_loss_fn(advantages, ratio)

                pg_losses.append(policy_loss.item())
                clip_fraction = th.mean((th.abs(ratio - 1) > clip_range).float()).item()
                clip_fractions.append(clip_fraction)

                if self.clip_range_vf is None:
                    values_pred = values
                else:
                    values_pred = rollout_data.old_values + th.clamp(
                        values - rollout_data.old_values, -clip_range_vf, clip_range_vf
                    )
                value_loss = F.mse_loss(rollout_data.returns, values_pred)
                value_losses.append(value_loss.item())

                if entropy is None:
                    entropy_loss = -th.mean(-log_prob)
                else:
                    entropy_loss = -th.mean(entropy)

                entropy_losses.append(entropy_loss.item())

                loss = policy_loss + self.ent_coef * entropy_loss + self.vf_coef * value_loss
                if self.extra_loss is not None:
                    loss = loss + self.extra_loss(rollout_data)

                with th.no_grad():
                    log_ratio = log_prob - rollout_data.old_log_prob
                    approx_kl_div = th.mean((th.exp(log_ratio) - 1) - log_ratio).cpu().numpy()
                    approx_kl_divs.append(approx_kl_div)

                if self.target_kl is not None and approx_kl_div > 1.5 * self.target_kl:
                    continue_training = False
                    if self.verbose >= 1:
                        print(f"Early stopping at step {epoch} due to reaching max kl: {approx_kl_div:.2f}")
                    break

                self.policy.optimizer.zero_grad()
                loss.backward()
                if self.project_gradient is not None:
                    self.project_gradient()
                th.nn.utils.clip_grad_norm_(self.policy.parameters(), self.max_grad_norm)
                self.policy.optimizer.step()

            self._n_updates += 1
            if not continue_training:
                break

        explained_var = explained_variance(self.rollout_buffer.values.flatten(), self.rollout_buffer.returns.flatten())

        self.logger.record("train/entropy_loss", np.mean(entropy_losses))
        self.logger.record("train/policy_gradient_loss", np.mean(pg_losses))
        self.logger.record("train/value_loss", np.mean(value_losses))
        self.logger.record("train/approx_kl", np.mean(approx_kl_divs))
        self.logger.record("train/clip_fraction", np.mean(clip_fractions))
        self.logger.record("train/loss", loss.item())
        self.logger.record("train/explained_variance", explained_var)
        if hasattr(self.policy, "log_std"):
            self.logger.record("train/std", th.exp(self.policy.log_std).mean().item())

        self.logger.record("train/n_updates", self._n_updates, exclude="tensorboard")
        self.logger.record("train/clip_range", clip_range)
        if self.clip_range_vf is not None:
            self.logger.record("train/clip_range_vf", clip_range_vf)


# ---------------------------------------------------------------------------
# Helpers shared by the methods
# ---------------------------------------------------------------------------
def actor_logits(policy, obs: th.Tensor) -> th.Tensor:
    """Action logits of an SB3 ActorCriticPolicy."""
    latent = policy.mlp_extractor.forward_actor(policy.extract_features(obs, policy.pi_features_extractor))
    return policy.action_net(latent)


def flat_grad(params) -> th.Tensor:
    return th.cat([(p.grad if p.grad is not None else th.zeros_like(p)).reshape(-1) for p in params])


def set_flat_grad(params, g: th.Tensor) -> None:
    i = 0
    for p in params:
        n = p.numel()
        p.grad = g[i:i + n].view_as(p).clone()
        i += n


def last_rollout(model: PPO) -> dict:
    """The rollout buffer's transitions, flattened over (step, env), with next states and done flags."""
    buf = model.rollout_buffer
    n_steps, n_envs = buf.buffer_size, buf.n_envs
    obs = buf.observations.reshape(n_steps, n_envs, -1)
    next_obs = np.concatenate([obs[1:], np.asarray(model._last_obs, dtype=np.float32)[None]], 0)
    done = np.concatenate([buf.episode_starts[1:], np.asarray(model._last_episode_starts, dtype=np.float32)[None]], 0)
    with th.no_grad():
        flat = th.as_tensor(obs.reshape(n_steps * n_envs, -1))
        mu = th.softmax(actor_logits(model.policy, flat), 1).numpy()
    return {
        "obs": obs.reshape(n_steps * n_envs, -1).astype(np.float32),
        "actions": buf.actions.reshape(-1).astype(np.int64),
        "rewards": buf.rewards.reshape(-1).astype(np.float32),
        "next_obs": next_obs.reshape(n_steps * n_envs, -1).astype(np.float32),
        "done": done.reshape(-1).astype(np.float32),
        "mu": mu.astype(np.float32),
        "values": buf.values.reshape(-1).astype(np.float32),
        "log_probs": buf.log_probs.reshape(-1).astype(np.float32),
        "advantages": buf.advantages.reshape(-1).astype(np.float32),
        "returns": buf.returns.reshape(-1).astype(np.float32),
    }


def ppo_memory_loss(model: PPO, mem: dict) -> th.Tensor:
    """PPO's own loss (clipped surrogate + vf_coef * value loss) on stored transitions."""
    obs = th.as_tensor(mem["obs"])
    values, log_prob, _ = model.policy.evaluate_actions(obs, th.as_tensor(mem["actions"]))
    adv = th.as_tensor(mem["advantages"])
    adv = (adv - adv.mean()) / (adv.std() + 1e-8)
    ratio = th.exp(log_prob - th.as_tensor(mem["log_probs"]))
    clip = model.clip_range(model._current_progress_remaining)
    policy_loss = -th.min(adv * ratio, adv * th.clamp(ratio, 1 - clip, 1 + clip)).mean()
    return policy_loss + model.vf_coef * F.mse_loss(th.as_tensor(mem["returns"]), values.flatten())


# ---------------------------------------------------------------------------
# Methods
# ---------------------------------------------------------------------------
class LwFPPO:
    def __init__(self, model: ContinualPPO, n_tasks: int, n_features: int, lam: float, temperature: float):
        self.model, self.K, self.d, self.lam, self.T = model, n_tasks, n_features, float(lam), float(temperature)
        self.old = None
        self.old_tasks: list[int] = []

    def start_task(self, k: int) -> None:
        self.old_tasks = list(range(k))
        if k:
            self.old = copy.deepcopy(self.model.policy)
            for p in self.old.parameters():
                p.requires_grad_(False)
            self.model.extra_loss = self.loss

    def loss(self, rollout_data) -> th.Tensor:
        obs = rollout_data.observations
        total = 0.0
        for j in self.old_tasks:
            obs_j = obs.clone()
            obs_j[:, self.d:] = 0.0
            obs_j[:, self.d + j] = 1.0
            with th.no_grad():
                p_old = th.softmax(actor_logits(self.old, obs_j) / self.T, 1)
            total = total - (p_old * th.log_softmax(actor_logits(self.model.policy, obs_j) / self.T, 1)).sum(1).mean()
        return self.lam * total


class Reservoir:
    """Vitter's algorithm R over a stream of transition batches."""

    def __init__(self, capacity: int, rng: np.random.Generator) -> None:
        self.capacity, self.rng, self.size, self.seen, self.fields = int(capacity), rng, 0, 0, None

    def add(self, batch: dict) -> None:
        n = len(batch["actions"])
        if self.fields is None:
            self.fields = {k: np.zeros((self.capacity,) + v.shape[1:], dtype=v.dtype) for k, v in batch.items()}
        free = min(self.capacity - self.size, n)
        if free:
            for k, v in batch.items():
                self.fields[k][self.size:self.size + free] = v[:free]
            self.size += free
        rest = np.arange(free, n)
        if rest.size:
            j = (self.rng.random(rest.size) * (self.seen + rest + 1)).astype(np.int64)
            keep = j < self.capacity
            slots, sources = j[keep], rest[keep]
            last = np.unique(slots[::-1], return_index=True)[1]
            slots, sources = slots[::-1][last], sources[::-1][last]
            for k, v in batch.items():
                self.fields[k][slots] = v[sources]
        self.seen += n

    def sample(self, rng: np.random.Generator, n: int) -> dict:
        index = rng.integers(0, self.size, n)
        return {k: v[index] for k, v in self.fields.items()}


class ClearPPO:
    def __init__(self, model: ContinualPPO, capacity: int, policy_cloning: float, value_cloning: float,
                 rng: np.random.Generator, batch_rng: np.random.Generator):
        self.model, self.wp, self.wv, self.batch_rng = model, float(policy_cloning), float(value_cloning), batch_rng
        self.memory = Reservoir(capacity, rng)
        self.stream: list[dict] = []

    def on_rollout_end(self) -> None:
        self.stream.append(last_rollout(self.model))

    def end_task(self) -> None:
        for batch in self.stream:  # collection order
            self.memory.add({k: batch[k] for k in ("obs", "actions", "rewards", "next_obs", "done", "mu", "values")})
        self.stream = []

    def start_task(self, k: int) -> None:
        self.stream = []
        if k and self.memory.size:
            self.model.extra_loss = self.loss

    def loss(self, rollout_data) -> th.Tensor:
        m = self.model
        mem = self.memory.sample(self.batch_rng, len(rollout_data.actions))
        obs, next_obs = th.as_tensor(mem["obs"]), th.as_tensor(mem["next_obs"])
        actions = th.as_tensor(mem["actions"])
        values, log_prob, _ = m.policy.evaluate_actions(obs, actions)
        values = values.flatten()
        logits = actor_logits(m.policy, obs)
        mu = th.as_tensor(mem["mu"]).clamp_min(1e-8)
        with th.no_grad():
            next_v = m.policy.predict_values(next_obs).flatten()
            rho = th.clamp(th.exp(log_prob) / mu.gather(1, actions[:, None]).squeeze(1), max=1.0)
            delta = th.as_tensor(mem["rewards"]) + m.gamma * (1.0 - th.as_tensor(mem["done"])) * next_v - values
            v_target = values + rho * delta
        policy_loss = -(rho * delta * log_prob).mean()
        value_loss = F.mse_loss(values, v_target)
        kl = (mu * (mu.log() - th.log_softmax(logits, 1))).sum(1).mean()
        value_clone = F.mse_loss(values, th.as_tensor(mem["values"]))
        return policy_loss + m.vf_coef * value_loss + self.wp * kl + self.wv * value_clone


class GemPPO:
    """GEM (``variant="gem"``) or A-GEM (``variant="agem"``)."""

    def __init__(self, model: ContinualPPO, variant: str, memory_per_task: int, agem_batch: int,
                 rng: np.random.Generator):
        self.model, self.variant, self.M, self.batch, self.rng = model, variant, int(memory_per_task), int(agem_batch), rng
        self.memories: list[dict] = []
        self.latest = None
        self.params = [p for p in model.policy.parameters() if p.requires_grad]
        self.projections = 0
        self.steps = 0

    def on_rollout_end(self) -> None:
        self.latest = last_rollout(self.model)

    def end_task(self) -> None:
        index = self.rng.choice(len(self.latest["actions"]), self.M, replace=False)
        self.memories.append({k: v[index] for k, v in self.latest.items()})

    def start_task(self, k: int) -> None:
        if k and self.memories:
            self.model.project_gradient = self.project

    def memory_gradient(self, mem: dict) -> th.Tensor:
        saved = [p.grad for p in self.params]
        for p in self.params:
            p.grad = None
        ppo_memory_loss(self.model, mem).backward()
        g = flat_grad(self.params)
        for p, s in zip(self.params, saved):
            p.grad = s
        return g

    def project(self) -> None:
        self.steps += 1
        g = flat_grad(self.params)
        if self.variant == "agem":
            pool = {k: np.concatenate([m[k] for m in self.memories]) for k in self.memories[0]}
            index = self.rng.choice(len(pool["actions"]), min(self.batch, len(pool["actions"])), replace=False)
            g_ref = self.memory_gradient({k: v[index] for k, v in pool.items()})
            dot = float(g @ g_ref)
            if dot < 0:
                g = g - dot / float(g_ref @ g_ref + 1e-12) * g_ref
                self.projections += 1
                set_flat_grad(self.params, g)
            return
        G = th.stack([self.memory_gradient(m) for m in self.memories])  # [K, P]
        if (G @ g >= 0).all():
            return
        self.projections += 1
        set_flat_grad(self.params, gem_project(g, G))


def gem_project(g: th.Tensor, G: th.Tensor) -> th.Tensor:
    """GEM's projection: argmin ||g~ - g||^2 s.t. G g~ >= 0, via the dual min_v 1/2 v'GG'v + (Gg)'v, v >= 0, solved
    exactly by enumerating active sets (K is small); g~ = g + G'v."""
    A = (G @ G.T).double()
    b = (G @ g).double()
    K = len(b)
    best, best_value = th.zeros(K, dtype=th.float64), 0.0
    for r in range(1, K + 1):
        for active in itertools.combinations(range(K), r):
            idx = list(active)
            try:
                v_a = th.linalg.solve(A[idx][:, idx] + 1e-10 * th.eye(len(idx), dtype=th.float64), -b[idx])
            except RuntimeError:
                continue
            if (v_a < -1e-12).any():
                continue
            v = th.zeros(K, dtype=th.float64)
            v[idx] = v_a.clamp_min(0.0)
            value = float(0.5 * v @ A @ v + b @ v)
            if value < best_value:
                best, best_value = v, value
    return g + (G.T.double() @ best).to(g.dtype)


class RolloutHook(BaseCallback):
    def __init__(self, method) -> None:
        super().__init__()
        self.method = method

    def _on_step(self) -> bool:
        return True

    def _on_rollout_end(self) -> None:
        self.method.on_rollout_end()


def check_equivalence(make_env, seed: int = 0, steps: int = 8192) -> bool:
    """ContinualPPO without hooks against SB3 PPO: identical parameters after `steps` steps."""
    kwargs = dict(seed=seed, device="cpu", verbose=0, n_steps=256, batch_size=64, n_epochs=4,
                  policy_kwargs={"net_arch": [64, 64], "activation_fn": th.nn.ReLU})
    params = []
    for cls in (PPO, ContinualPPO):  # built and trained one after the other: each model re-seeds the global RNGs
        model = cls("MlpPolicy", make_env(), **kwargs)
        model.learn(steps)
        params.append([p.detach().clone() for p in model.policy.parameters()])
    return all(th.equal(p, q) for p, q in zip(*params))
