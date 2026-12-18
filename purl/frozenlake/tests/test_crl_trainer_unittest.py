"""The hook trainer reproduces the project's PPO loops exactly (crl_baselines.trainer)."""

from __future__ import annotations

import copy
import dataclasses
import unittest

import numpy as np
import torch

from purl.frozenlake.core.methods.crl_baselines.base import RunContext
from purl.frozenlake.core.methods.crl_baselines.regularizers import EWC
from purl.frozenlake.core.methods.crl_baselines.trainer import (
    TrainHooks,
    continual_ppo_train,
)
from purl.frozenlake.core.methods.source_train import (
    build_actor_critic,
    make_env_from_layout,
)
from purl.shared.ewc_ppo import EWCPPOConfig, compute_ewc_state, ewc_ppo_train
from purl.shared.ppo_utils import PPOConfig, ppo_train

MAP = ["SFF", "FHF", "FFG"]
CFG = PPOConfig(seed=7, total_timesteps=300, eval_episodes=2, rollout_steps=64, update_epochs=2, minibatch_size=32,
                gamma=0.9, eval_gamma=0.9, gae_lambda=0.95, clip_coef=0.2, ent_coef=0.05, vf_coef=0.5, lr=1e-3,
                max_grad_norm=0.5, device="cpu")


def _envs():
    kw = dict(task_num=-1.0, is_slippery=True, success_rate=0.8)
    return make_env_from_layout(MAP, 10, shaped=True, **kw), make_env_from_layout(MAP, 10, shaped=False, **kw)


def _nets(seed: int = 0):
    torch.manual_seed(seed)
    actor, _ = build_actor_critic(obs_dim=3, hidden=16, activation="relu")
    torch.manual_seed(seed + 1)
    _, critic = build_actor_critic(obs_dim=3, hidden=16, activation="relu")
    return actor, critic


def _equal(a: torch.nn.Module, b: torch.nn.Module) -> bool:
    return all(torch.equal(x, y) for x, y in zip(a.state_dict().values(), b.state_dict().values()))


class TrainerTests(unittest.TestCase):
    def setUp(self) -> None:
        torch.set_num_threads(1)

    def test_no_hooks_is_bit_identical_to_ppo_train(self) -> None:
        actor, critic = _nets()
        env, eval_env = _envs()
        ref_actor, ref_critic, data = ppo_train(env, CFG, actor_warm_start=actor, critic_warm_start=critic,
                                                early_stop_eval_env=eval_env, return_training_data=True)
        a, c = copy.deepcopy(actor), copy.deepcopy(critic)
        env, eval_env = _envs()
        stats = continual_ppo_train(env, CFG, a, c, early_stop_eval_env=eval_env)
        self.assertTrue(_equal(ref_actor, a))
        self.assertTrue(_equal(ref_critic, c))
        np.testing.assert_array_equal(np.asarray(data["states"]), stats.states)
        self.assertEqual(stats.interactions, CFG.total_timesteps)
        self.assertEqual(stats.gradient_steps, 5 * CFG.update_epochs * 2)  # 4 full rollouts + 1 of 44 steps

    def test_ewc_hook_is_bit_identical_to_ewc_ppo_train(self) -> None:
        actor, critic = _nets()
        states = np.random.default_rng(0).uniform(0, 1, size=(200, 3)).astype(np.float32)
        states[:, 2] = -1.0
        torch.manual_seed(3)
        ewc_state = compute_ewc_state(actor, states, fisher_sample_size=100, seed=1)
        with torch.no_grad():  # move away from the anchor so the penalty is active
            for p in actor.parameters():
                p.add_(0.05)
        env, eval_env = _envs()
        ref_actor, ref_critic, _ = ewc_ppo_train(
            env, EWCPPOConfig(**dataclasses.asdict(CFG), ewc_lambda=500.0, ewc_apply_to_critic=False),
            ewc_states=[ewc_state], actor_warm_start=actor, critic_warm_start=critic, early_stop_eval_env=eval_env,
            return_training_data=True)
        a, c = copy.deepcopy(actor), copy.deepcopy(critic)
        run = RunContext(seed=0, task_nums=[-1.0, 1.0], hidden=16, activation="relu", horizon=10, gamma=0.9)
        method = EWC({"ewc_lambda": 500.0}, run, a)
        method.ewc_states = [ewc_state]
        env, eval_env = _envs()
        continual_ppo_train(env, CFG, a, c, hooks=method, early_stop_eval_env=eval_env)
        self.assertTrue(_equal(ref_actor, a))
        self.assertTrue(_equal(ref_critic, c))

    def test_same_seed_same_run_and_valid_actions(self) -> None:
        results = []
        for _ in range(2):
            actor, critic = _nets()
            env, eval_env = _envs()
            stats = continual_ppo_train(env, CFG, actor, critic, early_stop_eval_env=eval_env)
            results.append((actor, stats))
        self.assertTrue(_equal(results[0][0], results[1][0]))

        actions = []

        class Recorder(TrainHooks):
            def on_rollout(self, batch):
                actions.append(batch.actions.copy())
                self_check.assertTrue(np.isfinite(batch.logits).all())

        self_check = self
        actor, critic = _nets()
        env, eval_env = _envs()
        continual_ppo_train(env, CFG, actor, critic, hooks=Recorder(), early_stop_eval_env=eval_env)
        acts = np.concatenate(actions)
        self.assertTrue(set(np.unique(acts)) <= {0, 1, 2, 3})
        self.assertEqual(len(acts), CFG.total_timesteps)

    def test_rollout_logits_match_the_logp_ppo_trains_on(self) -> None:
        batches = []

        class Recorder(TrainHooks):
            def on_rollout(self, batch):
                batches.append(batch)

        actor, critic = _nets()
        env, eval_env = _envs()
        continual_ppo_train(env, dataclasses.replace(CFG, total_timesteps=64), actor, critic, hooks=Recorder(),
                            early_stop_eval_env=eval_env)
        b = batches[0]
        logp = torch.log_softmax(torch.as_tensor(b.logits), -1).gather(-1, torch.as_tensor(b.actions)[:, None])[:, 0]
        np.testing.assert_allclose(logp.numpy(), b.logp, rtol=0, atol=1e-6)


if __name__ == "__main__":
    unittest.main()
