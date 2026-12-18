"""Continual-RL baselines: integration (every method over a tiny 3-task sequence) and each method's defining invariants."""

from __future__ import annotations

import copy
import itertools
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch

from purl.frozenlake.core.methods import continual_baselines as runner
from purl.frozenlake.core.methods.continual_certified import (
    policy_returns,
    true_task,
)
from purl.frozenlake.core.methods.crl_baselines import vtrace
from purl.frozenlake.core.methods.crl_baselines.base import RunContext
from purl.frozenlake.core.methods.crl_baselines.distillation import (
    LwF,
    kd_loss,
    with_task_id,
)
from purl.frozenlake.core.methods.crl_baselines.evaluation import (
    monte_carlo_return,
    optimal_return,
)
from purl.frozenlake.core.methods.crl_baselines.gradient_episodic import (
    AGEM,
    agem_project,
    gem_dual_active_set,
    gem_dual_nnls,
    gem_project,
)
from purl.frozenlake.core.methods.crl_baselines.memory import (
    SegmentReservoir,
    TaskMemory,
)
from purl.frozenlake.core.methods.crl_baselines.multitask import (
    MultiTaskEnv,
)
from purl.frozenlake.core.methods.crl_baselines.policy_consolidation import (
    PolicyConsolidation,
    kl_categorical,
)
from purl.frozenlake.core.methods.crl_baselines.progress_compress import (
    ProgressCompress,
)
from purl.frozenlake.core.methods.crl_baselines.registry import (
    METHODS,
    make_method,
)
from purl.frozenlake.core.methods.crl_baselines.regularizers import (
    EWC,
    SI,
    mas_importance,
)
from purl.frozenlake.core.methods.crl_baselines.replay import replay_loss
from purl.frozenlake.core.methods.crl_baselines.trainer import (
    RolloutBatch,
    StepContext,
)
from purl.frozenlake.core.methods.source_train import (
    build_actor_critic,
    make_env_from_layout,
)
from purl.shared.ewc_ppo import compute_ewc_state

PPO = {"total_timesteps": 256, "eval_episodes": 2, "rollout_steps": 64, "update_epochs": 2, "minibatch_size": 32,
       "gamma": "horizon", "gae_lambda": 0.95, "clip_coef": 0.2, "ent_coef": 0.01, "vf_coef": 0.5, "lr": 0.001,
       "max_grad_norm": 0.5}
SEQ = {
    "grid_size": 3, "is_slippery": True, "success_rate": 0.8, "max_episode_steps": 10, "discount": "horizon",
    "tasks": [{"name": "t1", "task_num": -1.0, "map": ["SFF", "FHF", "FFG"]},
              {"name": "t2", "task_num": 0.0, "map": ["FFG", "FHF", "SFF"]},
              {"name": "t3", "task_num": 1.0, "map": ["FFS", "FHF", "GFF"]}],
    "hidden": 16, "activation": "relu", "train_shaped": True, "ppo_first": dict(PPO), "ppo_later": dict(PPO),
}
SMALL = {
    "finetune": {}, "ewc": {"ewc_lambda": 50.0, "fisher_sample_size": 64}, "si": {"si_c": 1.0, "si_xi": 0.1},
    "mas": {"mas_lambda": 1.0, "importance_sample_size": 64}, "lwf": {"lwf_lambda": 1.0},
    "er": {"buffer_transitions": 512, "segment_length": 16, "replay_fraction": 0.5},
    "clear": {"buffer_transitions": 512, "segment_length": 16, "replay_fraction": 0.5, "policy_cloning": 0.01,
              "value_cloning": 0.005},
    "agem": {"memory_per_task": 128, "ref_batch": 32}, "gem": {"memory_per_task": 128, "task_batch": 32, "margin": 0.5},
    "pc": {"n_policies": 3}, "klppo": {}, "packnet": {"retrain_fraction": 0.25}, "pnn": {},
    "pnc": {"ewc_lambda": 1.0, "fisher_sample_size": 64}, "multitask": {}, "single_task": {},
}
RUN = RunContext(seed=0, task_nums=[-1.0, 0.0, 1.0], hidden=16, activation="relu", horizon=10, gamma=0.9)


def _actor(seed: int = 0) -> torch.nn.Sequential:
    torch.manual_seed(seed)
    return build_actor_critic(obs_dim=3, hidden=16, activation="relu")[0]


def _critic(seed: int = 1) -> torch.nn.Sequential:
    torch.manual_seed(seed)
    return build_actor_critic(obs_dim=3, hidden=16, activation="relu")[1]


def _equal(a: torch.nn.Module, b: torch.nn.Module) -> bool:
    return all(torch.equal(x, y) for x, y in zip(a.state_dict().values(), b.state_dict().values()))


_RESULTS: dict[str, dict] = {}
_TMP = tempfile.TemporaryDirectory()


def run_method(name: str, tag: str = "a") -> dict:
    """Run a method over the 3-task sequence once (cached); the output folder is kept for checkpoint tests."""
    key = f"{name}/{tag}"
    if key not in _RESULTS:
        out = Path(_TMP.name) / key
        out.mkdir(parents=True)
        result = runner.run_sequence("test", copy.deepcopy(SEQ), name, SMALL[name], 0, out, mc_episodes=20)
        _RESULTS[key] = {"result": result, "dir": out}
    return _RESULTS[key]


def _rollout(obs: np.ndarray, actions: np.ndarray, logits: np.ndarray, values: np.ndarray, dones: np.ndarray,
             rewards: np.ndarray) -> RolloutBatch:
    logp = torch.log_softmax(torch.as_tensor(logits), -1).gather(-1, torch.as_tensor(actions)[:, None])[:, 0].numpy()
    adv = torch.linspace(-1, 1, len(actions))
    return RolloutBatch(obs=obs, actions=actions, logp=logp, logits=logits, rewards=rewards, dones=dones,
                        values=values, raw_advantages=adv.numpy(), adv=adv, returns=values, last_obs=obs[-1],
                        last_value=0.0, global_step=len(actions))


def _ctx(actor: torch.nn.Module, critic: torch.nn.Module, obs: torch.Tensor) -> StepContext:
    logits = actor(obs)
    dist = torch.distributions.Categorical(logits=logits)
    act = torch.zeros(len(obs), dtype=torch.int64)
    return StepContext(mb_idx=np.arange(len(obs)), obs=obs, actions=act, old_logp=dist.log_prob(act).detach(),
                       adv=torch.ones(len(obs)), returns=torch.zeros(len(obs)), logits=logits, dist=dist,
                       new_logp=dist.log_prob(act), entropy=dist.entropy().mean(), actor=actor, critic=critic,
                       actor_params=list(actor.parameters()), critic_params=list(critic.parameters()), cfg=None,  # type: ignore[arg-type]
                       rollout=None, global_step=0)  # type: ignore[arg-type]


class IntegrationTests(unittest.TestCase):
    """Every method: runs, valid finite returns, task transitions, checkpoints and reproducibility."""

    @classmethod
    def setUpClass(cls) -> None:
        torch.set_num_threads(1)

    def test_every_method_runs_and_returns_valid_values(self) -> None:
        for name in METHODS:
            with self.subTest(method=name):
                r = run_method(name)["result"]
                R = np.array(r["returns_greedy"])
                self.assertEqual(R.shape, (3, 3))
                final = R[:, -1]
                self.assertTrue(np.isfinite(final).all() and (final >= 0).all() and (final <= 1).all())
                if name != "multitask":
                    self.assertTrue(np.isfinite(R).all())
                    self.assertEqual([t["ppo_steps"] for t in r["tasks"]], [256, 256, 256])
                self.assertIsNone(r["guarantee_holds"])
                for est in r["monte_carlo"]["estimates"]:
                    self.assertTrue(0.0 <= est["greedy"]["mean"] <= 1.0)

    def test_policies_output_valid_action_logits(self) -> None:
        x = true_task(SEQ["tasks"][0], SEQ, 0.9)["x"].float()
        for name in METHODS:
            if name == "multitask":
                continue
            with self.subTest(method=name):
                method = self._reload(name, task=3)
                for i in range(3):
                    logits = method.policy_for_task(i, 2)(x)
                    self.assertEqual(tuple(logits.shape), (len(x), 4))
                    self.assertTrue(torch.isfinite(logits).all())

    def _reload(self, name: str, task: int):
        out = run_method(name)["dir"]
        method = make_method(name, SMALL[name], RUN, _actor(0))
        method.load_state_dict(torch.load(out / f"task{task}" / "method_state.pt", weights_only=False),
                               critic_template=_critic())
        return method

    def test_checkpoints_reproduce_every_evaluated_policy(self) -> None:
        trues = [true_task(t, SEQ, 0.9) for t in SEQ["tasks"]]
        for name in METHODS:
            if name == "multitask":
                continue
            with self.subTest(method=name):
                r = run_method(name)["result"]
                for j in range(3):
                    method = self._reload(name, task=j + 1)
                    for i in range(3):
                        g, s = policy_returns(method.policy_for_task(i, j), trues[i], 10, 1.0)
                        self.assertEqual(g, r["returns_greedy"][i][j])
                        self.assertEqual(s, r["returns_sampled"][i][j])

    def test_same_seed_reproduces_the_run(self) -> None:
        for name in ("si", "clear", "gem", "pc", "packnet", "pnc"):
            with self.subTest(method=name):
                a, b = run_method(name, "a")["result"], run_method(name, "b")["result"]
                self.assertEqual(a["returns_greedy"], b["returns_greedy"])
                self.assertEqual(a["returns_sampled"], b["returns_sampled"])

    def test_task_one_matches_fine_tuning_unless_the_method_changes_it(self) -> None:
        ft = np.array(run_method("finetune")["result"]["returns_sampled"])[:, 0]
        for name in ("ewc", "si", "mas", "lwf", "agem", "gem", "pnn", "single_task"):
            with self.subTest(method=name):
                np.testing.assert_array_equal(np.array(run_method(name)["result"]["returns_sampled"])[:, 0], ft)

    def test_task_aware_methods_retain_earlier_tasks_exactly(self) -> None:
        for name in ("packnet", "pnn", "single_task"):
            for key in ("returns_greedy", "returns_sampled"):
                R = np.array(run_method(name)["result"][key])
                for i, j in itertools.combinations_with_replacement(range(3), 2):
                    self.assertEqual(R[i, j], R[i, i], (name, key, i, j))

    def test_result_records_inference_protocol_and_storage(self) -> None:
        for name, shared in (("finetune", True), ("packnet", False), ("pnn", False), ("pnc", True)):
            r = run_method(name)["result"]
            self.assertEqual(r["inference"]["shared_policy"], shared)
            self.assertEqual(r["inference"]["task_id_required_at_inference"], not shared)
        pnn = run_method("pnn")["result"]["tasks"][-1]["storage"]
        self.assertEqual(len(pnn["params_per_column"]), 3)
        self.assertTrue(pnn["params_per_column"][0] < pnn["params_per_column"][1] < pnn["params_per_column"][2])
        self.assertEqual(run_method("er")["result"]["tasks"][-1]["storage"]["memory_transitions"], 512)


class RegularizerTests(unittest.TestCase):
    def test_ewc_penalty_and_gradient_are_the_closed_form(self) -> None:
        actor = _actor()
        states = np.random.default_rng(0).uniform(0, 1, (50, 3)).astype(np.float32)
        state = compute_ewc_state(actor, states, fisher_sample_size=50, seed=0)
        method = EWC({"ewc_lambda": 10.0}, RUN, actor)
        method.ewc_states = [state]
        with torch.no_grad():
            for p in actor.parameters():
                p.add_(0.1)
        loss = method.extra_loss(_ctx(actor, _critic(), torch.as_tensor(states)))
        expected = 5.0 * sum((state.fisher_actor[n] * (p - state.star_actor[n]) ** 2).sum()
                             for n, p in actor.named_parameters())
        self.assertAlmostEqual(float(loss), float(expected), places=5)
        self.assertGreater(float(loss), 0.0)
        actor.zero_grad(set_to_none=True)  # compute_ewc_state leaves its last per-state gradient behind
        loss.backward()
        for n, p in actor.named_parameters():
            torch.testing.assert_close(p.grad, 10.0 * state.fisher_actor[n] * (p - state.star_actor[n]))

    def test_si_path_integral_on_a_quadratic(self) -> None:
        # L(theta) = 1/2 a (theta - b)^2 under SGD: the path integral -sum g * dtheta equals the loss decrease.
        actor = torch.nn.Sequential(torch.nn.Linear(1, 1, bias=False))
        method = SI({"si_c": 2.0, "si_xi": 0.1}, RUN, actor)
        method.before_task(0)
        a, b, lr = 3.0, 1.0, 0.05
        w = actor[0].weight
        theta0 = float(w)
        opt = torch.optim.SGD(actor.parameters(), lr=lr)
        ctx = _ctx_param(actor)
        manual = 0.0
        for _ in range(40):
            opt.zero_grad()
            (0.5 * a * (w - b) ** 2).sum().backward()
            g, before = float(w.grad), float(w)
            method.transform_gradients(ctx)
            opt.step()
            method.after_step(ctx)
            manual += -g * (float(w) - before)
        theta1 = float(w)
        self.assertAlmostEqual(float(method.w[0]), manual, places=5)
        loss_drop = 0.5 * a * ((theta0 - b) ** 2 - (theta1 - b) ** 2)
        self.assertAlmostEqual(manual, loss_drop, delta=0.1 * loss_drop)  # SGD on a quadratic: 1 - a lr / 2
        method.after_task(0, None)  # type: ignore[arg-type]
        self.assertAlmostEqual(float(method.omega[0]), manual / ((theta1 - theta0) ** 2 + 0.1), places=5)
        self.assertEqual(float(method.anchor[0]), theta1)
        self.assertEqual(float(method.w[0]), 0.0)
        # Task 2: importance accumulates, and the penalty gradient 2 c Omega (theta - anchor) is added.
        method.before_task(1)
        with torch.no_grad():
            w.add_(0.5)
        opt.zero_grad()
        (0.0 * w).sum().backward()
        method.transform_gradients(ctx)
        self.assertAlmostEqual(float(w.grad), 2 * 2.0 * float(method.omega[0]) * 0.5, places=5)
        self.assertEqual(float(method._g[0]), 0.0)  # the path integral sees the unregularised gradient
        omega1 = float(method.omega[0])
        method.w = [torch.full_like(w, 0.3)]
        method.after_task(1, None)  # type: ignore[arg-type]
        self.assertGreater(float(method.omega[0]), omega1)

    def test_si_importance_is_relu_of_the_running_total(self) -> None:
        actor = torch.nn.Sequential(torch.nn.Linear(1, 2, bias=False))
        method = SI({"si_c": 1.0, "si_xi": 0.1}, RUN, actor)
        method.before_task(0)
        method.w = [torch.tensor([[-5.0], [1.0]])]
        method.after_task(0, None)  # type: ignore[arg-type]
        self.assertEqual(float(method.omega[0][0, 0]), 0.0)
        self.assertGreater(float(method.omega[0][1, 0]), 0.0)

    def test_mas_importance_is_the_per_state_gradient_magnitude(self) -> None:
        actor = _actor()
        states = np.random.default_rng(1).uniform(0, 1, (7, 3)).astype(np.float32)
        omega = mas_importance(actor, states)
        params = dict(actor.named_parameters())
        jac = torch.func.vmap(torch.func.grad(
            lambda p, x: (torch.func.functional_call(actor, p, (x[None],)) ** 2).sum()), in_dims=(None, 0))(
            {k: v.detach() for k, v in params.items()}, torch.as_tensor(states))
        for o, name in zip(omega, params):
            torch.testing.assert_close(o, jac[name].abs().mean(0))


def _ctx_param(actor: torch.nn.Module) -> StepContext:
    return StepContext(mb_idx=np.arange(1), obs=torch.zeros(1, 1), actions=torch.zeros(1, dtype=torch.int64),
                       old_logp=torch.zeros(1), adv=torch.zeros(1), returns=torch.zeros(1), logits=torch.zeros(1, 1),
                       dist=None, new_logp=torch.zeros(1), entropy=torch.zeros(()), actor=actor, critic=None,  # type: ignore[arg-type]
                       actor_params=list(actor.parameters()), critic_params=[], cfg=None, rollout=None,  # type: ignore[arg-type]
                       global_step=0)


class DistillationTests(unittest.TestCase):
    def test_lwf_teacher_is_frozen_and_distils_old_task_ids(self) -> None:
        actor = _actor()
        method = LwF({"lwf_lambda": 2.0}, RunContext(0, [-1.0, 0.0, 1.0], 16, "relu", 10, 0.9), actor)
        method.before_task(0)
        self.assertIsNone(method.extra_loss(_ctx(actor, _critic(), torch.zeros(4, 3))))
        method.before_task(2)
        self.assertEqual(method.old_task_nums, [-1.0, 0.0])
        self.assertTrue(all(not p.requires_grad for p in method.teacher.parameters()))
        obs = torch.rand(8, 3)
        obs[:, 2] = 1.0
        self.assertAlmostEqual(float(method.extra_loss(_ctx(actor, _critic(), obs))), 0.0, places=6)  # student = teacher
        teacher_before = copy.deepcopy(method.teacher.state_dict())
        with torch.no_grad():
            for p in actor.parameters():
                p.add_(0.1)
        loss = method.extra_loss(_ctx(actor, _critic(), obs))
        expected = 2.0 * torch.stack([kd_loss(actor(with_task_id(obs, t)), method.teacher(with_task_id(obs, t)), 2.0)
                                      for t in (-1.0, 0.0)]).mean()
        self.assertAlmostEqual(float(loss), float(expected), places=6)
        loss.backward()
        self.assertTrue(all(torch.equal(teacher_before[k], v) for k, v in method.teacher.state_dict().items()))
        self.assertTrue(torch.equal(with_task_id(obs, -1.0)[:, 2], torch.full((8,), -1.0)))


class ReplayTests(unittest.TestCase):
    def test_reservoir_keeps_valid_segments_and_samples_uniformly(self) -> None:
        kept = np.zeros(40)
        for trial in range(300):
            res = SegmentReservoir(16 * 10, 16, 3, 4, np.random.default_rng(trial))
            for k in range(40):  # 40 segments of one step each, tagged by obs[:, 0] = k
                obs = np.full((16, 3), k, dtype=np.float32)
                res.add_rollout(_rollout(obs, np.zeros(16, dtype=np.int64), np.zeros((16, 4), dtype=np.float32),
                                         np.zeros(16, dtype=np.float32), np.zeros(16, dtype=np.float32),
                                         np.zeros(16, dtype=np.float32)), task=k // 10)
            kept[res.obs[:, 0, 0].astype(int)] += 1
        self.assertEqual(res.size, 10)
        # every segment is kept with probability 10/40; 300 trials -> mean 75, sd ~7.5
        self.assertLess(np.abs(kept - 75).max(), 35)
        self.assertEqual(sorted(res.task_counts()), sorted(set(res.task[:res.size].tolist())))

    def test_reservoir_segments_carry_consistent_behaviour_data(self) -> None:
        rng = np.random.default_rng(3)
        obs = rng.uniform(0, 1, (40, 3)).astype(np.float32)
        logits = rng.normal(size=(40, 4)).astype(np.float32)
        actions = rng.integers(0, 4, 40)
        batch = _rollout(obs, actions, logits, rng.normal(size=40).astype(np.float32), np.zeros(40, np.float32),
                         rng.normal(size=40).astype(np.float32))
        res = SegmentReservoir(1000, 16, 3, 4, np.random.default_rng(0))
        res.add_rollout(batch, task=2)
        self.assertEqual(res.size, 2)  # the 8-step remainder is dropped
        np.testing.assert_array_equal(res.obs[1], obs[16:32])
        np.testing.assert_array_equal(res.boot_obs[0], obs[16])
        np.testing.assert_array_equal(res.boot_obs[1], obs[32])
        logp = torch.log_softmax(torch.as_tensor(res.logits[0]), -1).gather(
            -1, torch.as_tensor(res.actions[0])[:, None])[:, 0]
        np.testing.assert_allclose(logp.numpy(), batch.logp[:16], atol=1e-6)

    def test_vtrace_on_policy_is_the_n_step_return(self) -> None:
        torch.manual_seed(0)
        T, B, gamma = 6, 3, 0.9
        logits = torch.randn(T, B, 4)
        rewards, values, boot = torch.randn(T, B), torch.randn(T, B), torch.randn(B)
        dones = torch.zeros(T, B)
        dones[2, 0] = 1.0
        out = vtrace.from_logits(logits, logits, torch.randint(0, 4, (T, B)), gamma * (1 - dones), rewards, values,
                                 boot)
        expected = torch.zeros(T, B)
        for b in range(B):
            for s in range(T):
                g, disc = 0.0, 1.0
                for t in range(s, T):
                    g += disc * rewards[t, b]
                    disc *= gamma * (1 - dones[t, b])
                expected[s, b] = g + disc * boot[b]
        torch.testing.assert_close(out.vs, expected)

    def test_cloning_losses_vanish_when_policy_and_values_are_unchanged(self) -> None:
        actor, critic = _actor(), _critic()
        obs = torch.rand(2, 16, 3)
        with torch.no_grad():
            seg = {"obs": obs, "actions": torch.randint(0, 4, (2, 16)), "rewards": torch.randn(2, 16),
                   "dones": torch.zeros(2, 16), "logits": actor(obs.reshape(32, 3)).reshape(2, 16, 4),
                   "values": critic(obs.reshape(32, 3)).reshape(2, 16), "boot_obs": torch.rand(2, 3)}
        _, info = replay_loss(actor, critic, seg, 0.9, 0.5, 0.01, 0.005)
        self.assertAlmostEqual(info["policy_cloning_kl"], 0.0, places=6)
        self.assertAlmostEqual(info["value_cloning_mse"], 0.0, places=10)
        loss_er, info_er = replay_loss(actor, critic, seg, 0.9, 0.5, 0.0, 0.0)
        self.assertNotIn("policy_cloning_kl", info_er)


class GradientEpisodicTests(unittest.TestCase):
    def test_agem_projection(self) -> None:
        g_ref = torch.tensor([1.0, 0.0, 2.0])
        g = torch.tensor([-3.0, 1.0, 0.5])
        out, projected = agem_project(g, g_ref)
        self.assertTrue(projected)
        self.assertGreaterEqual(float(out @ g_ref), -1e-6)
        same, projected = agem_project(torch.tensor([1.0, 5.0, 0.0]), g_ref)
        self.assertFalse(projected)
        self.assertTrue(torch.equal(same, torch.tensor([1.0, 5.0, 0.0])))

    def test_agem_leaves_the_critic_gradient_alone(self) -> None:
        actor, critic = _actor(), _critic()
        method = AGEM({"memory_per_task": 64, "ref_batch": 32}, RUN, actor)
        mem = TaskMemory(64)
        obs = np.random.default_rng(0).uniform(0, 1, (64, 3)).astype(np.float32)
        with torch.no_grad():
            logits = actor(torch.as_tensor(obs)).numpy()
        mem.add_rollout(_rollout(obs, np.zeros(64, dtype=np.int64), logits, np.zeros(64, np.float32),
                                 np.zeros(64, np.float32), np.zeros(64, np.float32)))
        method.memories = [mem.finalize()]
        method.union = method.memories[0]
        x = torch.as_tensor(obs[:16])
        ctx = _ctx(actor, critic, x)
        (-ctx.new_logp.mean() + critic(x).sum()).backward()
        critic_grads = [p.grad.clone() for p in critic.parameters()]
        method.transform_gradients(ctx)
        self.assertTrue(all(torch.equal(a, p.grad) for a, p in zip(critic_grads, critic.parameters())))
        self.assertEqual(method.constrained_steps, 1)

    def test_gem_dual_satisfies_kkt_and_matches_nnls(self) -> None:
        rng = np.random.default_rng(0)
        for trial in range(200):
            t = int(rng.integers(1, 5))
            G = rng.normal(size=(t, 12))
            g = rng.normal(size=12) - 0.5 * G.sum(0)
            margin = float(rng.choice([0.0, 0.5, 1.0]))
            v = gem_dual_active_set(G, g, margin)
            P = G @ G.T + 1e-3 * np.eye(t)
            grad = P @ v + G @ g
            self.assertTrue((v >= margin - 1e-9).all())
            self.assertTrue((grad >= -1e-8).all())
            np.testing.assert_allclose((v - margin) * grad, 0.0, atol=1e-8)
            np.testing.assert_allclose(v, gem_dual_nnls(G, g, margin), atol=1e-6)
            g_new = G.T @ v + g
            self.assertTrue((G @ g_new >= -1e-3 * v - 1e-8).all())  # = grad - eps v

    def test_gem_projects_only_on_violation(self) -> None:
        G = torch.tensor([[1.0, 0.0], [0.0, 1.0]])
        g = torch.tensor([0.5, 0.2])
        out, projected = gem_project(g, G, margin=0.5)
        self.assertFalse(projected)
        self.assertTrue(torch.equal(out, g))
        out, projected = gem_project(torch.tensor([-1.0, 0.3]), G, margin=0.0)
        self.assertTrue(projected)
        self.assertTrue(bool((G @ out >= -1e-3).all()))


class ConsolidationTests(unittest.TestCase):
    def test_kl_direction(self) -> None:
        p = torch.log_softmax(torch.tensor([[1.0, 0.0, -1.0, 0.5]]), -1)
        q = torch.log_softmax(torch.tensor([[0.0, 0.0, 0.0, 0.0]]), -1)
        self.assertAlmostEqual(float(kl_categorical(p, q)), float((p.exp() * (p - q)).sum()), places=6)
        self.assertNotAlmostEqual(float(kl_categorical(p, q)), float(kl_categorical(q, p)), places=3)

    def test_pc_cascade_learning_rates_and_snapshots(self) -> None:
        actor = _actor()
        method = PolicyConsolidation({"n_policies": 4, "omega": 4.0, "omega12": 1.0, "beta": 0.5}, RUN, actor)
        self.assertEqual(len(method.hidden), 3)
        self.assertTrue(all(_equal(h, actor) for h in method.hidden))  # var_init='equal'
        self.assertEqual(method.betas, [0.5, 2.0, 8.0, 32.0])
        obs = np.random.default_rng(0).uniform(0, 1, (8, 3)).astype(np.float32)
        with torch.no_grad():
            logits = actor(torch.as_tensor(obs)).numpy()
        method.on_rollout(_rollout(obs, np.zeros(8, dtype=np.int64), logits, np.zeros(8, np.float32),
                                   np.zeros(8, np.float32), np.zeros(8, np.float32)))
        self.assertFalse(method._old_logp.requires_grad)
        ctx = _ctx(actor, _critic(), torch.as_tensor(obs))
        self.assertAlmostEqual(float(method.extra_loss(ctx).detach()), 0.0, places=6)  # all policies = snapshots
        with torch.no_grad():
            actor[4].bias.add_(torch.tensor([1.0, 0.0, 0.0, 0.0]))
        ctx = _ctx(actor, _critic(), torch.as_tensor(obs))
        loss = method.extra_loss(ctx)
        cur = torch.log_softmax(actor(torch.as_tensor(obs)), -1)
        expected = 0.5 * kl_categorical(cur, method._old_logp[0]) + 1.0 * kl_categorical(cur, method._old_logp[1])
        self.assertAlmostEqual(float(loss), float(expected), places=5)
        loss.backward()
        self.assertTrue(all(p.grad is not None for p in actor.parameters()))
        self.assertLess(float(method.hidden[0][0].weight.grad.abs().max()), 1e-6)  # hidden = snapshots: no force
        r = run_method("pc")["result"]
        self.assertTrue(r["inference"]["shared_policy"])

    def test_pc_hidden_policies_learn_at_scaled_rates(self) -> None:
        out = run_method("pc")["dir"]
        state = torch.load(out / "task3" / "method_state.pt", weights_only=False)
        lrs = [o["param_groups"][0]["lr"] for o in state["hidden_opts"]]
        np.testing.assert_allclose(lrs, [1e-3 / 4.0, 1e-3 / 16.0])
        init = _actor(0)
        self.assertFalse(all(torch.equal(a, b) for a, b in zip(state["hidden"][0].values(), init.state_dict().values())))

    def test_progress_compress_freezes_the_right_network_in_each_phase(self) -> None:
        captured = {}
        original_compress = ProgressCompress._compress

        def spy(self, j, env, cfg, view, steps, states, offset, curve_cb):
            captured.setdefault("kb_at_compress", []).append(copy.deepcopy(self.actor.state_dict()))
            captured.setdefault("ac_at_compress", []).append(copy.deepcopy(self.ac.state_dict()))
            out = original_compress(self, j, env, cfg, view, steps, states, offset, curve_cb)
            captured.setdefault("ac_after", []).append(copy.deepcopy(self.ac.state_dict()))
            return out

        ProgressCompress._compress = spy
        try:
            out = Path(_TMP.name) / "pnc_spy"
            out.mkdir()
            runner.run_sequence("test", copy.deepcopy(SEQ), "pnc", SMALL["pnc"], 0, out, mc_episodes=0)
        finally:
            ProgressCompress._compress = original_compress
        kb0 = _actor(0).state_dict()
        self.assertTrue(all(torch.equal(kb0[k], v) for k, v in captured["kb_at_compress"][0].items()))  # progress
        for before, after in zip(captured["ac_at_compress"], captured["ac_after"]):
            self.assertTrue(all(torch.equal(before[k], after[k]) for k in before))  # compress
        state = torch.load(out / "task3" / "method_state.pt", weights_only=False)
        for f in state["fisher_star"].values():
            self.assertAlmostEqual(float(torch.norm(f)), 1.0, places=5)


class ArchitecturalTests(unittest.TestCase):
    def test_packnet_owners_partition_and_frozen_weights_stay_fixed(self) -> None:
        out = run_method("packnet")["dir"]
        s1 = torch.load(out / "task1" / "method_state.pt", weights_only=False)
        s3 = torch.load(out / "task3" / "method_state.pt", weights_only=False)
        for idx, owner in s3["owners"].items():
            frozen = s1["owners"][idx] == 0
            self.assertTrue(torch.equal(s3["owners"][idx][frozen], owner[frozen]))
            w1 = s1["actor"][f"{idx}.weight"]
            w3 = s3["actor"][f"{idx}.weight"]
            self.assertTrue(torch.equal(w1[frozen], w3[frozen]))  # task-1 entries never move again
            self.assertTrue(bool((w1[~frozen] == 0).all()))  # released entries were zeroed
        for key in ("0.bias", "2.bias", "4.bias"):
            self.assertTrue(torch.equal(s1["actor"][key], s3["actor"][key]))  # biases frozen after task 1
        self.assertTrue(s1["biases_frozen"])

    def test_pnn_earlier_columns_are_frozen_and_laterals_point_backwards(self) -> None:
        out = run_method("pnn")["dir"]
        s1 = torch.load(out / "task1" / "method_state.pt", weights_only=False)
        s3 = torch.load(out / "task3" / "method_state.pt", weights_only=False)
        for k, v in s1["columns"].items():
            self.assertTrue(torch.equal(v, s3["columns"][k]), k)
        method = make_method("pnn", {}, RUN, _actor(0))
        method.load_state_dict(s3)
        self.assertEqual([c.num_prev for c in method.columns], [0, 1, 2])
        self.assertEqual(tuple(method.columns[2].a2.alphas.shape), (2,))


class EvaluationTests(unittest.TestCase):
    def test_multitask_env_task_id_matches_the_sampled_task(self) -> None:
        envs = [make_env_from_layout(t["map"], 10, task_num=t["task_num"], shaped=False, is_slippery=True,
                                     success_rate=0.8) for t in SEQ["tasks"]]
        env = MultiTaskEnv(envs)
        env.reset(seed=3)
        seen = set()
        for _ in range(60):
            obs, info = env.reset()
            self.assertEqual(float(obs[2]), SEQ["tasks"][info["task"]]["task_num"])
            self.assertIs(env.envs[env.current], envs[info["task"]])
            seen.add(info["task"])
        self.assertEqual(seen, {0, 1, 2})

    def test_monte_carlo_agrees_with_the_exact_return(self) -> None:
        actor = _actor(5)
        task = true_task(SEQ["tasks"][0], SEQ, 0.9)
        exact_g, exact_s = policy_returns(actor, task, 10, 1.0)
        dyn = {"is_slippery": True, "success_rate": 0.8}
        for sampled, exact in ((False, exact_g), (True, exact_s)):
            mean, se = monte_carlo_return(actor, SEQ["tasks"][0]["map"], -1.0, dyn, 10, 0.9, 4000, [1, 2, 3],
                                          sampled=sampled)
            self.assertLess(abs(mean - exact), 4 * max(se, 1e-3))
        self.assertGreaterEqual(optimal_return(task["model"], 10), max(exact_g, exact_s))


if __name__ == "__main__":
    unittest.main()
