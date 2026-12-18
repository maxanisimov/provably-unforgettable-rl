"""Multitask joint training for the control-suite runners: the joint-training reference of the FrozenLake pipeline's
CRL baselines (purl/frozenlake/core/methods/crl_baselines/multitask.py,
``MultiTask`` / ``MultiTaskEnv``), ported to the discrete SAC (run_voloshin_mountaincar_continual_rl.py,
run_discrete_continual_rl.py --algo sac) and SB3 PPO (run_discrete_continual_rl.py --algo ppo) runners.

``--method multitask``: ONE learner of the suite's usual kind (same network, settings and initialisation as the plain
learner) is trained on all K tasks at once. Every episode runs on a task drawn uniformly at random (a private
generator), with that task's one-hot id in the actor's input, for K times the per-task budget, i.e. the same total
number of environment interactions as the sequential methods.
- SAC: one replay buffer over the whole run (FIFO, the learner's ``buffer_size``), the usual ``learning_starts`` uniform
  random steps once at the start, one update per step. Each task's environment is seeded on its first episode with the
  runner's ``env_seed(seed, k)``; the episode-to-task draws use their own generator, so actions, transitions and task
  draws never share a stream.
- PPO: each of the 16 vectorised environments is a ``JointTaskEnv`` that draws the task at every reset; one
  VecNormalize (reward normalisation) over the mixed stream, where the sequential runs used a fresh one per task.

It sees every task throughout, so it is an upper reference, not a continual learner.

Logging: the run is split into K phases of the per-task budget. After phase k the curve gets an ``end_<task k>`` row
and ``probs_after_<task k>.npy`` / ``model_after_<task k>``: the JOINT policy after (k + 1) / K of the budget (not a
task boundary). The runners' reports and compares work unchanged; the metrics loader (purl/certified_crl/metrics/
loaders.py) marks these runs non-sequential, so AP uses the final row and AIP / AF are undefined. Episodes per task are
written to ``multitask.json``.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

TAG_TASK_SAMPLER = 61  # private generator tags (the runners use 2-6 for actions, batches and baselines)
TAG_TASK_ENV = 62


def _derived_seed(seed: int, k: int, tag: int) -> int:
    return int(np.random.SeedSequence([int(seed), int(k), int(tag)]).generate_state(1)[0] % (2 ** 31))


def method_settings() -> dict:
    return {"task_sampling": "uniform per episode", "joint_budget": "K x per-task steps"}


def label(algo: str) -> str:
    return f"{algo} multitask (joint training)"


# ---------------------------------------------------------------------------
# SAC (both runners)
# ---------------------------------------------------------------------------
def train_sac_joint(*, agent, make_env, names: list[str], n_states: int, n_actions: int, steps: list[int], cfg: dict,
                    seed: int, env_seed, recorder, policy, diagnostics, eval_every: int, seed_dir: Path,
                    after_update=None) -> None:
    """Joint SAC on all tasks. ``agent`` is the runner's DiscreteSAC over the feature table whose row k * n_states + s
    is state s under task k's id; ``make_env(k)`` builds task k's (Monitor-wrapped) environment over state ids;
    ``steps[k]`` is phase k's length (the per-task budget); ``env_seed(k)`` seeds task k's first episode;
    ``after_update()`` runs after every gradient step (e.g. the runner's entropy-temperature cap)."""
    import torch

    from purl.experiments import run_voloshin_mountaincar_rl as single_task

    K = len(names)
    total = int(sum(steps))
    capacity = min(int(cfg["buffer_size"]), total)
    states = np.zeros(capacity, dtype=np.int64)
    actions = np.zeros(capacity, dtype=np.int64)
    rewards = np.zeros(capacity, dtype=np.float32)
    next_states = np.zeros(capacity, dtype=np.int64)
    terminated_flags = np.zeros(capacity, dtype=np.float32)
    action_rng = np.random.default_rng(np.random.SeedSequence([single_task.ACTION_SEED_TAG, seed, 2]))
    batch_rng = np.random.default_rng(np.random.SeedSequence([single_task.ACTION_SEED_TAG, seed, 3]))
    task_rng = np.random.default_rng(np.random.SeedSequence([single_task.ACTION_SEED_TAG, seed, TAG_TASK_SAMPLER]))
    envs = [make_env(k) for k in range(K)]
    started = [False] * K
    episodes = np.zeros(K, dtype=np.int64)
    steps_on = np.zeros(K, dtype=np.int64)

    def new_episode() -> tuple[int, int]:
        k = int(task_rng.integers(K))
        if started[k]:
            s, _ = envs[k].reset()
        else:
            s, _ = envs[k].reset(seed=env_seed(k))
            started[k] = True
        episodes[k] += 1
        return k, int(s)

    recorder.log(policy, 0, "init", diagnostics())
    task, state = new_episode()
    size, t = 0, 0
    for phase, name in enumerate(names):
        for i in range(int(steps[phase])):
            t += 1
            offset = task * n_states
            if t <= cfg["learning_starts"]:
                action = int(action_rng.integers(n_actions))
            else:
                with torch.no_grad():
                    probs = torch.softmax(agent.logits(offset + state), dim=0)
                cumulative = np.cumsum(probs.numpy().astype(np.float64))
                action = int(min(np.searchsorted(cumulative, action_rng.random(), side="right"), n_actions - 1))
            next_state, reward, terminated, truncated, _ = envs[task].step(action)
            slot = (t - 1) % capacity
            states[slot], actions[slot], rewards[slot] = offset + state, action, reward
            next_states[slot], terminated_flags[slot] = offset + int(next_state), float(terminated)
            size = min(size + 1, capacity)
            steps_on[task] += 1
            state = int(next_state)
            if terminated or truncated:
                task, state = new_episode()
            if t > cfg["learning_starts"] and t % cfg["train_freq"] == 0:
                for _ in range(cfg["gradient_steps"]):
                    index = batch_rng.integers(0, size, cfg["batch_size"])
                    agent.update(states[index], actions[index], rewards[index], next_states[index],
                                 terminated_flags[index])
                    if after_update is not None:
                        after_update()
            if t % eval_every == 0 and i + 1 < steps[phase]:
                recorder.log(policy, t, name, diagnostics())
        tables = recorder.log(policy, t, f"end_{name}", diagnostics())
        torch.save(agent.state_dict(), seed_dir / f"model_after_{name}.pt")
        recorder.end_stage(name, tables)
        _write_record(seed_dir, names, episodes, steps_on, t)
    for env in envs:
        env.close()


def _write_record(seed_dir: Path, names, episodes, steps_on, t: int) -> None:
    (seed_dir / "multitask.json").write_text(json.dumps({
        "timesteps": int(t), "episodes_per_task": dict(zip(names, map(int, episodes))),
        "steps_per_task": dict(zip(names, map(int, steps_on)))}, indent=1))


# ---------------------------------------------------------------------------
# PPO (run_discrete_continual_rl.py)
# ---------------------------------------------------------------------------
def make_joint_env_class():
    import gymnasium as gym

    class JointTaskEnv(gym.Env):
        """FrozenLake's MultiTaskEnv for the finite-MDP suites: every reset draws a task uniformly at random (own
        generator) and runs an episode on it; observations are the feature rows of (task, state)."""

        def __init__(self, task_envs: list, features: np.ndarray, n_states: int) -> None:
            self.envs, self.features, self.n_states = task_envs, features, int(n_states)
            self.observation_space = gym.spaces.Box(-np.inf, np.inf, (features.shape[1],), np.float32)
            self.action_space = task_envs[0].action_space
            self._rng = np.random.default_rng(0)
            self._seeds = [None] * len(task_envs)
            self.current = 0

        def reset(self, *, seed: int | None = None, options: dict | None = None):
            if seed is not None:
                self._rng = np.random.default_rng(np.random.SeedSequence([int(seed), TAG_TASK_SAMPLER]))
                self._seeds = [_derived_seed(int(seed), k, TAG_TASK_ENV) for k in range(len(self.envs))]
            self.current = int(self._rng.integers(len(self.envs)))
            k = self.current
            s, info = self.envs[k].reset(seed=self._seeds[k])
            self._seeds[k] = None  # seeded on the task's first episode only
            return self.features[k * self.n_states + int(s)], {**info, "task": k}

        def step(self, action):
            k = self.current
            s, reward, terminated, truncated, info = self.envs[k].step(action)
            return self.features[k * self.n_states + int(s)], reward, terminated, truncated, {**info, "task": k}

        def close(self) -> None:
            for env in self.envs:
                env.close()

    return JointTaskEnv


def train_ppo_joint(*, suite, features: np.ndarray, names: list[str], n_states: int, steps_per_task: int,
                    ppo_settings: dict, net_arch: list[int], n_envs: int, seed: int, vec_seed: int, recorder,
                    eval_every: int, seed_dir: Path) -> None:
    """Joint SB3 PPO on all tasks: ``n_envs`` JointTaskEnvs, one VecNormalize, K phases of ``steps_per_task``."""
    import torch
    from stable_baselines3 import PPO
    from stable_baselines3.common.callbacks import BaseCallback
    from stable_baselines3.common.vec_env import DummyVecEnv, VecMonitor, VecNormalize

    K = len(names)
    gamma = ppo_settings["gamma"]
    JointTaskEnv = make_joint_env_class()

    def factory(i: int):
        return lambda: JointTaskEnv([suite.env(k, gamma) for k in range(K)], features, n_states)

    vec = VecMonitor(DummyVecEnv([factory(i) for i in range(n_envs)]),
                     filename=str(seed_dir / "training_joint.monitor.csv"), info_keywords=("is_success", "task"))
    vec = VecNormalize(vec, norm_obs=False, norm_reward=True, gamma=gamma)
    vec.seed(vec_seed)
    model = PPO("MlpPolicy", vec, seed=seed, device="cpu", verbose=0,
                policy_kwargs={"net_arch": net_arch, "activation_fn": torch.nn.ReLU}, **ppo_settings)
    tables = [torch.as_tensor(features[k * n_states:(k + 1) * n_states]) for k in range(K)]

    def policy(k: int) -> np.ndarray:
        with torch.no_grad():
            return model.policy.get_distribution(tables[k]).distribution.probs.numpy().astype(np.float64)

    class Curve(BaseCallback):
        def __init__(self, stage: str):
            super().__init__()
            self.stage = stage

        def _on_step(self) -> bool:
            return True

        def _on_rollout_start(self) -> None:
            if self.num_timesteps - recorder.curve[-1]["timesteps"] >= eval_every:
                recorder.log(policy, self.num_timesteps, self.stage)

    recorder.log(policy, 0, "init")
    for name in names:
        model.learn(steps_per_task, callback=Curve(name), reset_num_timesteps=False, progress_bar=False)
        tables_k = recorder.log(policy, model.num_timesteps, f"end_{name}")
        model.save(seed_dir / f"model_after_{name}.zip")
        torch.save({"actor": torch.nn.Sequential(*model.policy.mlp_extractor.policy_net,
                                                 model.policy.action_net).state_dict()},
                   seed_dir / f"model_after_{name}.pt")
        recorder.end_stage(name, tables_k)
    episodes = np.zeros(K, dtype=np.int64)
    monitor = seed_dir / "training_joint.monitor.csv"
    if monitor.exists():
        import csv

        with monitor.open() as handle:
            next(handle)  # SB3's JSON header line
            for row in csv.DictReader(handle):
                episodes[int(float(row["task"]))] += 1
    (seed_dir / "multitask.json").write_text(json.dumps({
        "timesteps": int(model.num_timesteps), "episodes_per_task": dict(zip(names, map(int, episodes)))}, indent=1))
    vec.close()
