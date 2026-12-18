"""Reference learners that are not sequential continual learners.

``MultiTask`` (the multitask oracle): one actor and one critic trained jointly on all tasks with the same PPO, on an
environment that draws a task uniformly at random for every episode (``MultiTaskEnv``), for K times the per-task budget
(the same total number of interactions as the sequential methods). It has access to every task's environment throughout,
so it is an upper reference, not a continual learner. Being trained from a random initialisation, it uses ``ppo_first``.

``SingleTask`` (independent networks): a freshly initialised actor per task (the same initialisation as task 1),
trained with ``ppo_first`` for the per-task budget; task i is evaluated with its own network (task-aware). Task 1 is
exactly fine-tuning's task 1. It is the from-scratch reference for forward transfer.
"""

from __future__ import annotations

import gymnasium as gym
import numpy as np
import torch

from purl.frozenlake.core.methods.crl_baselines.base import (
    ContinualMethod,
    build_isolated,
    derived_seed,
    n_params,
)
from purl.frozenlake.core.methods.crl_baselines.trainer import (
    continual_ppo_train,
)
from purl.frozenlake.core.methods.source_train import build_actor_critic

TAG_TASK_SAMPLER = 51
TAG_TASK_ENV = 52


class MultiTaskEnv(gym.Env):
    """Each reset draws one of the task environments uniformly at random (own generator) and runs an episode on it."""

    def __init__(self, envs: list[gym.Env]):
        self.envs = envs
        self.observation_space = envs[0].observation_space
        self.action_space = envs[0].action_space
        self._rng = np.random.default_rng(0)
        self.current = 0
        self.episodes_per_task = np.zeros(len(envs), dtype=np.int64)

    def reset(self, *, seed: int | None = None, options: dict | None = None):
        if seed is not None:
            self._rng = np.random.default_rng(np.random.SeedSequence([int(seed), TAG_TASK_SAMPLER]))
            for i, env in enumerate(self.envs):
                env.reset(seed=derived_seed(int(seed), i, TAG_TASK_ENV))
        self.current = int(self._rng.integers(len(self.envs)))
        self.episodes_per_task[self.current] += 1
        obs, info = self.envs[self.current].reset()
        return obs, {**info, "task": self.current}

    def step(self, action):
        obs, reward, terminated, truncated, info = self.envs[self.current].step(action)
        return obs, reward, terminated, truncated, {**info, "task": self.current}

    def close(self):
        for env in self.envs:
            env.close()


class MultiTask(ContinualMethod):
    name = "multitask"
    joint = True  # the runner trains it once on all tasks (run_multitask)


class SingleTask(ContinualMethod):
    name = "single_task"
    shared_policy = False
    task_id_required_at_inference = True

    def __init__(self, cfg, run, actor):
        super().__init__(cfg, run, actor)
        self.nets: list[torch.nn.Sequential] = [actor]

    def _fresh_actor(self) -> torch.nn.Sequential:
        def build() -> torch.nn.Sequential:
            # task 1's actor width (--actor-hidden; the sequence's hidden by default, so default runs are unchanged)
            return build_actor_critic(obs_dim=self.actor[0].in_features, hidden=self.actor[0].out_features,
                                      activation=self.run.activation)[0]

        return build_isolated(self.run.seed, build)  # type: ignore[return-value]  # same init as task 1

    def train_task(self, j, make_envs, critic0, cfg_first, cfg_later, curve_cb=None) -> dict:
        self.before_task(j)
        while len(self.nets) <= j:
            self.nets.append(self._fresh_actor())
        self.critic = critic0
        train_env, eval_env = make_envs()
        stats = continual_ppo_train(train_env, cfg_first, self.nets[j], self.critic, early_stop_eval_env=eval_env,
                                    curve_callback=curve_cb)
        return {"interactions": stats.interactions, "gradient_steps": stats.gradient_steps,
                "ppo_seconds": stats.seconds, "phases": [{"name": "ppo", "steps": stats.interactions}]}

    def policy_for_task(self, i: int, j: int) -> torch.nn.Module:
        return self.nets[min(i, j)]

    def state_dict(self) -> dict:
        return {"current_task": self.current_task, "nets": [n.state_dict() for n in self.nets]}

    def load_state_dict(self, state: dict, critic_template=None) -> None:
        while len(self.nets) < len(state["nets"]):
            self.nets.append(self._fresh_actor())
        for net, s in zip(self.nets, state["nets"]):
            net.load_state_dict(s)
        self.current_task = int(state["current_task"])

    def storage(self) -> dict:
        return {"inference_params": n_params(self.nets[0]), "stored_params": n_params(*self.nets), "mask_bits": 0,
                "memory_transitions": 0, "memory_bytes": 0}
