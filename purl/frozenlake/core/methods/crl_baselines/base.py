"""Common interface of the continual-RL baselines, and sequential fine-tuning.

A method owns the policy (``self.actor``: the seeded 3-128-128-4 ReLU actor that every method starts from) and is called
by the runner (``continual_baselines.run_sequence``) once per task:

    method.train_task(j, make_envs, critic0, cfg_first, cfg_later, curve_cb)   # before_task -> PPO -> after_task
    method.policy_for_task(i, j)                                               # the policy evaluated on task i
    method.state_dict() / load_state_dict()                                    # per-task checkpoints

It is also the ``TrainHooks`` object of its PPO run, so a method changes PPO only through the trainer's hooks. Shared
protocol (``continual_certified``): task 1 uses ``cfg_first`` (random init), later tasks ``cfg_later`` (warm actor), and
every task starts with the fresh critic ``critic0`` the runner builds under ``torch.manual_seed(1000 * seed + j)``.
Methods that train a freshly initialised network on a later task use ``cfg_first`` for it; methods that need one critic
across tasks keep their own (``critic_protocol = "persistent"``).

Randomness inside a PPO run must come from the method's private generators (``private_rng``) and new modules must be
built with ``build_isolated``, so that the global random streams, and hence the minibatch order and action samples,
are exactly those of fine-tuning.
"""

from __future__ import annotations

import dataclasses
from dataclasses import dataclass
from typing import Callable

import numpy as np
import torch

from purl.frozenlake.core.methods.crl_baselines.trainer import (
    TrainHooks,
    TrainStats,
    continual_ppo_train,
)
from purl.shared.ppo_utils import PPOConfig

OBS_TASK_INDEX = 2  # CoordObsWrapper: [row / (nrow - 1), col / (ncol - 1), task id]


@dataclass
class RunContext:
    seed: int
    task_nums: list[float]
    hidden: int
    activation: str
    horizon: int
    gamma: float

    @property
    def n_tasks(self) -> int:
        return len(self.task_nums)


def derived_seed(*keys: int) -> int:
    """A 32-bit seed derived from integer keys; independent of the global generators."""
    return int(np.random.SeedSequence([int(k) for k in keys]).generate_state(1)[0])


def private_rng(*keys: int) -> np.random.Generator:
    return np.random.default_rng(np.random.SeedSequence([int(k) for k in keys]))


def build_isolated(seed: int, build: Callable[[], torch.nn.Module]) -> torch.nn.Module:
    """Build a module under its own torch seed without touching the global torch generator."""
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)
        return build()


def n_params(*modules: torch.nn.Module) -> int:
    return int(sum(p.numel() for m in modules for p in m.parameters()))


def flat(tensors: list[torch.Tensor]) -> torch.Tensor:
    return torch.cat([t.reshape(-1) for t in tensors])


def write_flat(tensors: list[torch.Tensor], vector: torch.Tensor) -> None:
    offset = 0
    for t in tensors:
        n = t.numel()
        t.copy_(vector[offset:offset + n].view_as(t))
        offset += n


def actor_grads(params: list[torch.Tensor]) -> torch.Tensor:
    return flat([p.grad if p.grad is not None else torch.zeros_like(p) for p in params])


class ContinualMethod(TrainHooks):
    """Sequential fine-tuning: plain PPO on each task in turn, warm-starting the actor (no forgetting mitigation)."""

    name = "finetune"
    shared_policy = True  # one parameter vector serves every task
    task_id_required_at_inference = False  # beyond the task id that every observation carries
    critic_protocol = "fresh"  # "fresh": the runner's critic0 each task; "persistent": one critic for the sequence

    def __init__(self, cfg: dict, run: RunContext, actor: torch.nn.Sequential):
        self.cfg = dict(cfg)
        self.run = run
        self.actor = actor
        self.critic: torch.nn.Module | None = None
        self.current_task = -1
        self.replayed_samples = 0  # replayed transitions used in gradient steps (memory methods)
        self.extra_gradient_steps = 0  # gradient steps outside PPO's minibatch loop (e.g. distillation phases)

    # ---- task level -------------------------------------------------------------------------------------------------
    def task_ppo_config(self, j: int, cfg_first: PPOConfig, cfg_later: PPOConfig) -> PPOConfig:
        return cfg_first if j == 0 else cfg_later

    def critic_for_task(self, j: int, critic0: torch.nn.Module) -> torch.nn.Module:
        if self.critic_protocol == "persistent" and self.critic is not None:
            return self.critic
        return critic0

    def before_task(self, j: int) -> None:
        self.current_task = j

    def after_task(self, j: int, stats: TrainStats) -> None:
        pass

    def train_task(self, j: int, make_envs: Callable, critic0: torch.nn.Module, cfg_first: PPOConfig,
                   cfg_later: PPOConfig, curve_cb: Callable[[int], None] | None = None) -> dict:
        """Train on task j; returns per-task accounting for result.json."""
        self.before_task(j)
        cfg = self.task_ppo_config(j, cfg_first, cfg_later)
        self.critic = self.critic_for_task(j, critic0)
        train_env, eval_env = make_envs()
        stats = continual_ppo_train(train_env, cfg, self.actor, self.critic, hooks=self, early_stop_eval_env=eval_env,
                                    curve_callback=curve_cb)
        self.after_task(j, stats)
        return {"interactions": stats.interactions, "gradient_steps": stats.gradient_steps,
                "ppo_seconds": stats.seconds, "phases": [{"name": "ppo", "steps": stats.interactions}]}

    # ---- evaluation and checkpoints ---------------------------------------------------------------------------------
    def policy_for_task(self, i: int, j: int) -> torch.nn.Module:
        """Policy evaluated on task i after training through task j (0-based)."""
        return self.actor

    def state_dict(self) -> dict:
        state = {"actor": self.actor.state_dict(), "current_task": self.current_task}
        if self.critic_protocol == "persistent" and self.critic is not None:
            state["critic"] = self.critic.state_dict()
        return state

    def load_state_dict(self, state: dict, critic_template: torch.nn.Module | None = None) -> None:
        self.actor.load_state_dict(state["actor"])
        self.current_task = int(state.get("current_task", -1))
        if "critic" in state and critic_template is not None:
            critic_template.load_state_dict(state["critic"])
            self.critic = critic_template

    def storage(self) -> dict:
        """Parameter and memory accounting. inference_params: what evaluating one task needs; stored_params: all
        network parameters kept, including auxiliary copies; memory: stored transitions."""
        n = n_params(self.actor)
        return {"inference_params": n, "stored_params": n, "mask_bits": 0, "memory_transitions": 0,
                "memory_bytes": 0}

    def config_with(self, cfg: PPOConfig, **changes) -> PPOConfig:
        return dataclasses.replace(cfg, **changes)


class FineTune(ContinualMethod):
    name = "finetune"
