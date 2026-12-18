"""Tests of the adaptation-aware LID construction (core/methods/adaptive_lid, continual_adaptive_lid).

Soundness first: frozen coordinates have width 0, every candidate (checkpoints included) is re-verified for every
retained task, projection lands in a verified candidate under every selection rule, and the default search and the
hook trainer reproduce the existing MaxLID path bit for bit. A synthetic two-direction example checks that importance
biasing and selection prefer the direction that helps the next task.
"""

from __future__ import annotations

import copy
import dataclasses
import math
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch

from purl.frozenlake.core.methods.adapt_certified import (
    _grow_box,
    certify_source,
    float32_deployment_check,
    forward,
    greedy_allowed,
    to_float32_box,
)
from purl.frozenlake.core.methods.adaptive_lid import importance as imp
from purl.frozenlake.core.methods.adaptive_lid.lid_search import (
    Construction,
    build_candidates,
    linear_gain,
    soft_objective,
    verify_candidate,
)
from purl.frozenlake.core.methods.adaptive_lid.lookahead import (
    collect_lookahead_buffer,
)
from purl.frozenlake.core.methods.adaptive_lid.training import (
    RegionHooks,
    TransitionLog,
    train_task,
)
from purl.frozenlake.core.methods.continual_certified import (
    box_certificate,
    point_certificate,
    ppo_config,
    true_task,
)
from purl.frozenlake.core.methods.crl_baselines.trainer import StepContext
from purl.frozenlake.core.methods.source_train import (
    build_actor_critic,
    make_env_from_layout,
)
from purl.shared.ppo_utils import PPOConfig, ppo_train

SEQ = {"is_slippery": True, "success_rate": 0.8}
TASK = {"map": ["SFF", "FHF", "FFG"], "task_num": -1.0}
NEXT_A = {"map": ["FFG", "FHF", "SFF"], "task_num": 1.0}
NEXT_B = {"map": ["GFF", "FHF", "FFS"], "task_num": 1.0}
HORIZON, GAMMA = 10, 0.9
CERT_CFG = {"policy": "greedy", "temperature": 1.0, "guaranteed_source_reward": None, "retain_fraction": 1.0,
            "box_steps": 200, "box_lr": 0.05, "box_margin": 0.05, "init_half_width": 1e-5, "max_width": 10.0,
            "certify_every": 10, "pad": 1e-10}


def _setup(hidden: int = 8, seed: int = 0):
    task = true_task(TASK, SEQ, GAMMA)
    torch.manual_seed(seed)
    actor, _ = build_actor_critic(obs_dim=3, hidden=hidden, activation="relu")
    theta = [p.detach().double() for p in actor.parameters()]
    guaranteed = point_certificate(task["model"], task["live"], task["x"], theta, HORIZON, CERT_CFG)
    cert = {"model": task["model"], "live": task["live"], "x": task["x"], "guaranteed": guaranteed}
    return task, actor, theta, cert


def _env(task: dict, shaped: bool = True):
    return make_env_from_layout(task["map"], HORIZON, shaped=shaped, task_num=task["task_num"], is_slippery=True,
                                success_rate=0.8)


def _ppo_cfg(steps: int = 2048, seed: int = 3) -> PPOConfig:
    return PPOConfig(seed=seed, total_timesteps=steps, eval_episodes=2, rollout_steps=256, update_epochs=2,
                     minibatch_size=128, gamma=GAMMA, eval_gamma=GAMMA, gae_lambda=0.95, clip_coef=0.2,
                     ent_coef=0.05, vf_coef=0.5, lr=3e-3, max_grad_norm=0.5, device="cpu")


def _inside(params, lower, upper) -> bool:
    return all(bool(((p >= l) & (p <= u)).all()) for p, l, u in zip(params, lower, upper))


class ImportanceTests(unittest.TestCase):
    def test_empirical_fisher_matches_per_sample_gradients(self) -> None:
        _, actor, theta, _ = _setup()
        states = np.array([[0.0, 0.5, -1.0], [0.0, 0.5, -1.0], [1.0, 0.0, -1.0]], dtype=np.float32)
        actions = np.array([2, 2, 1])
        fisher = imp.empirical_fisher(theta, states, actions)
        net = copy.deepcopy(actor).double()
        expected = [torch.zeros_like(p) for p in theta]
        for s, a in zip(states, actions):
            log_pi = torch.log_softmax(net(torch.as_tensor(s).double()[None]), -1)[0, a]
            for e, g in zip(expected, torch.autograd.grad(log_pi, list(net.parameters()))):
                e.add_(g ** 2 / len(states))
        self.assertEqual([f.shape for f in fisher], [p.shape for p in actor.parameters()])
        for f, e in zip(fisher, expected):
            torch.testing.assert_close(f, e)
        self.assertTrue(all(bool(torch.isfinite(f).all()) for f in fisher))

    def test_input_that_is_always_zero_gets_zero_importance(self) -> None:
        _, _, theta, _ = _setup()
        states = np.array([[0.0, 0.5, 0.0], [0.5, 1.0, 0.0]], dtype=np.float32)  # task id 0: column 2 unused
        fisher = imp.empirical_fisher(theta, states, np.array([0, 3]))
        self.assertTrue(bool((fisher[0][:, 2] == 0).all()))
        self.assertTrue(bool((fisher[0][:, :2] > 0).any()))

    def test_select_by_rank_selects_exact_counts_with_ties(self) -> None:
        scores = [torch.tensor([[0.0, 0.0, 3.0], [0.0, 1.0, 2.0]], dtype=torch.float64), torch.zeros(4).double()]
        eligible = [torch.ones(2, 3, dtype=torch.bool), torch.tensor([True, True, False, True])]
        top, info = imp.select_by_rank(scores, eligible, 0.25, "top", seed=0)
        self.assertEqual(sum(int(m.sum()) for m in top), 2)  # round(0.25 * 9)
        self.assertTrue(bool(top[0][0, 2]) and bool(top[0][1, 2]))
        bottom, _ = imp.select_by_rank(scores, eligible, 0.5, "bottom", seed=0)
        self.assertEqual(sum(int(m.sum()) for m in bottom), 4)
        self.assertFalse(bool(bottom[0][0, 2]) or bool(bottom[0][1, 2]) or bool(bottom[0][1, 1]))
        self.assertFalse(bool(bottom[1][2]))  # never an ineligible parameter
        again, _ = imp.select_by_rank(scores, eligible, 0.5, "bottom", seed=0)
        self.assertTrue(all(torch.equal(a, b) for a, b in zip(bottom, again)))

    def test_online_si_equals_zenke_omega(self) -> None:
        _, actor, _, _ = _setup()
        actor = copy.deepcopy(actor)
        tracker = imp.OnlineSI(actor, xi=0.1)
        start = [p.detach().clone() for p in actor.parameters()]
        opt = torch.optim.SGD(actor.parameters(), lr=0.1)
        x = torch.tensor([[0.0, 0.5, -1.0], [1.0, 0.0, -1.0]])
        w = [torch.zeros_like(p) for p in actor.parameters()]
        for _ in range(5):
            loss = torch.log_softmax(actor(x), -1)[:, 0].mean().neg()
            opt.zero_grad()
            loss.backward()
            ctx = type("Ctx", (), {"actor_params": list(actor.parameters())})()
            g = [p.grad.clone() for p in actor.parameters()]
            before = [p.detach().clone() for p in actor.parameters()]
            tracker.transform_gradients(ctx)
            opt.step()
            tracker.after_step(ctx)
            for wi, gi, b, p in zip(w, g, before, actor.parameters()):
                wi.add_(-gi * (p.detach() - b))
        omega = tracker.importance()
        for o, wi, s, p in zip(omega, w, start, actor.parameters()):
            torch.testing.assert_close(o.float(), torch.relu(wi / ((p.detach() - s) ** 2 + 0.1)))

    def test_lookahead_importance_depends_on_the_next_task_and_is_finite(self) -> None:
        _, actor, theta, _ = _setup()
        scores = {}
        for name, nxt in (("a", NEXT_A), ("b", NEXT_B)):
            buf = collect_lookahead_buffer(actor, _env(nxt), 512, seed=11)
            g = imp.policy_gradient(theta, buf, GAMMA)
            si = imp.lookahead_si(theta, buf, GAMMA, steps=10)
            fisher = imp.empirical_fisher(theta, buf["states"], buf["actions"])
            for s in (g, si, fisher):
                self.assertEqual([t.shape for t in s], [p.shape for p in theta])
                self.assertTrue(all(bool(torch.isfinite(t).all()) for t in s))
            self.assertTrue(all(bool((t >= 0).all()) for t in si))
            scores[name] = g
        self.assertFalse(all(torch.allclose(a, b) for a, b in zip(scores["a"], scores["b"])))
        again = collect_lookahead_buffer(actor, _env(NEXT_A), 512, seed=11)
        first = collect_lookahead_buffer(actor, _env(NEXT_A), 512, seed=11)
        self.assertTrue(np.array_equal(again["actions"], first["actions"]))  # deterministic given the seed

    def test_policy_gradient_matches_brute_force_surrogate(self) -> None:
        _, actor, theta, _ = _setup()
        buf = collect_lookahead_buffer(actor, _env(NEXT_A), 400, seed=5)
        g = imp.policy_gradient(theta, buf, GAMMA)
        G, n = imp.discounted_returns(buf["rewards"], buf["dones"], GAMMA)
        A = (G - G.mean()) / (G.std() + 1e-8)
        net = copy.deepcopy(actor).double()
        logp = torch.log_softmax(net(torch.as_tensor(buf["states"][:n]).double()), -1)
        obj = (logp[torch.arange(n), torch.as_tensor(buf["actions"][:n])] * torch.as_tensor(A)).mean()
        for a, b in zip(g, torch.autograd.grad(obj, list(net.parameters()))):
            torch.testing.assert_close(a, b)


class SearchTests(unittest.TestCase):
    def test_default_search_is_unchanged_by_empty_options(self) -> None:
        task, _, theta, cert = _setup()
        args = (theta, task["model"], task["live"], task["x"], HORIZON, CERT_CFG)
        plain = certify_source(*args)
        none = certify_source(*args, frozen=None, extra_objective=None)
        zero = certify_source(*args, extra_objective=soft_objective(theta, [torch.ones_like(p) for p in theta],
                                                                    [torch.ones_like(p, dtype=torch.bool) for p in theta],
                                                                    1, 0.0, 5.0))
        for a, b, c in zip(plain["lower32"] + plain["upper32"], none["lower32"] + none["upper32"],
                           zero["lower32"] + zero["upper32"]):
            self.assertTrue(torch.equal(a, b))
            self.assertTrue(torch.equal(a, c))

    def test_frozen_coordinates_have_zero_width_in_every_candidate(self) -> None:
        task, actor, theta, cert = _setup()
        fisher = imp.empirical_fisher(theta, task["x"].float().numpy(), np.zeros(len(task["x"]), dtype=int))
        con = Construction(kind="hard", importance="fisher", fraction=0.3, checkpoint_every=50)
        out = build_candidates(theta, cert, [con], {("current", "fisher"): (fisher, None)}, None, [cert], HORIZON,
                               CERT_CFG, seed=0, log=lambda *_: None)
        self.assertGreater(len(out["candidates"]), 1)  # checkpoints and the final box
        sel = out["attempts"][0]["selection"]
        frozen = [(l == u) for l, u in zip(out["candidates"][-1].lower, out["candidates"][-1].upper)]
        n_frozen = sum(int(f.sum()) for f in frozen)
        self.assertGreaterEqual(n_frozen, sel["selected"])
        for c in out["candidates"]:
            self.assertTrue(c.meta["verified"])
            for l, u, t, f in zip(c.lower, c.upper, theta, frozen):
                self.assertTrue(torch.equal(l[f], t.float()[f]) and torch.equal(u[f], t.float()[f]))
            self.assertGreaterEqual(c.meta["frozen"], sel["selected"])

    def test_soft_bias_moves_width_towards_rewarded_parameters_and_away_from_penalised(self) -> None:
        task, _, theta, cert = _setup()
        beta = [torch.zeros_like(p) for p in theta]
        beta[2] = torch.ones_like(theta[2])  # the second-layer weights
        imps = {("lookahead", "fisher"): (beta, None), ("current", "fisher"): (beta, None)}
        cfg = {**CERT_CFG, "box_steps": 400}
        run = lambda c: build_candidates(theta, cert, [c], imps, None, [cert], HORIZON, cfg, 0,  # noqa: E731
                                         log=lambda *_: None)["candidates"][-1]
        base = run(Construction(kind="maxlid"))
        reward = run(Construction(kind="soft", importance="fisher", source="lookahead", lam=20.0))
        penalty = run(Construction(kind="soft", importance="fisher", source="current", lam=20.0))
        # the term is linear in the allowed displacement d_p (not its log), so compare the group's mean displacement
        disp = lambda c: float(torch.maximum(c.upper[2].double() - theta[2], theta[2] - c.lower[2].double()).mean())  # noqa: E731
        self.assertGreater(disp(reward), disp(base))
        self.assertLess(disp(penalty), disp(base))
        for c in (base, reward, penalty):
            self.assertTrue(c.meta["verified"])

    def test_soft_objective_value(self) -> None:
        theta = [torch.zeros(2, 2, dtype=torch.float64), torch.zeros(2, dtype=torch.float64)]
        beta = [torch.tensor([[1.0, 3.0], [0.0, 0.0]], dtype=torch.float64), torch.zeros(2, dtype=torch.float64)]
        movable = [torch.tensor([[True, True], [True, True]]), torch.zeros(2, dtype=torch.bool)]
        term = soft_objective(theta, beta, movable, sign=1, lam=2.0, half_cap=5.0)
        lower = [torch.full((2, 2), -1.0, dtype=torch.float64), torch.zeros(2, dtype=torch.float64)]
        upper = [torch.tensor([[2.0, 0.5], [1.0, 1.0]], dtype=torch.float64), torch.zeros(2, dtype=torch.float64)]
        # beta normalised to mean 1 over 4 movable: (1, 3, 0, 0); d = (2, 1, 1, 1); mean = (2 + 3) / 4
        self.assertAlmostEqual(float(term(lower, upper)), 2.0 * (5.0 / 4.0) / 5.0)
        direction = [torch.tensor([[-1.0, 1.0], [0.0, 0.0]], dtype=torch.float64), torch.zeros(2, dtype=torch.float64)]
        term_dir = soft_objective(theta, beta, movable, sign=1, lam=2.0, half_cap=5.0, direction=direction)
        self.assertAlmostEqual(float(term_dir(lower, upper)), 2.0 * ((1 * 1.0 + 3 * 0.5) / 4.0) / 5.0)

    def test_checkpointed_candidates_are_reverified_and_tampering_is_caught(self) -> None:
        task, actor, theta, cert = _setup()
        con = Construction(kind="maxlid", checkpoint_every=40)
        out = build_candidates(theta, cert, [con], {}, None, [cert], HORIZON, CERT_CFG, 0, log=lambda *_: None)
        steps = [c.meta["search_step"] for c in out["candidates"]]
        self.assertGreater(len(steps), 1)
        theta32 = [t.float() for t in theta]
        for c in out["candidates"]:
            check = verify_candidate(c.lower, c.upper, theta32, [cert], HORIZON, CERT_CFG)
            self.assertTrue(check["verified"])
            value = box_certificate(cert["model"], cert["live"], cert["x"], (c.lower, c.upper), HORIZON, CERT_CFG)
            self.assertGreaterEqual(value, cert["guaranteed"] - 1e-12)
        big = ([l - 5.0 for l in out["candidates"][-1].lower], [u + 5.0 for u in out["candidates"][-1].upper])
        self.assertFalse(verify_candidate(*big, theta32, [cert], HORIZON, CERT_CFG)["verified"])
        shifted = ([l + 1.0 for l in out["candidates"][-1].lower], [u + 1.0 for u in out["candidates"][-1].upper])
        self.assertFalse(verify_candidate(*shifted, theta32, [cert], HORIZON, CERT_CFG)["contains_theta"])

    def test_early_stopping_stops_the_search(self) -> None:
        task, _, theta, cert = _setup()
        cfg = {**CERT_CFG, "box_steps": 2000}
        con = Construction(kind="maxlid", checkpoint_every=20, early_stop_patience=2, early_stop_tol=1e9)
        out = build_candidates(theta, cert, [con], {}, None, [cert], HORIZON, cfg, 0, log=lambda *_: None)
        self.assertLess(max(c.meta["search_step"] for c in out["candidates"]), 200)

    def test_zero_width_outer_coordinates_are_pinned_not_fatal(self) -> None:
        task, _, theta, cert = _setup()
        lo, up = [t.float().clone() for t in theta], [t.float().clone() for t in theta]
        for k in range(len(lo)):
            lo[k] = lo[k] - 0.5
            up[k] = up[k] + 0.5
        lo[2][0, 0] = up[2][0, 0] = theta[2][0, 0].float()  # a zero-width coordinate in the outer region
        out = build_candidates(theta, cert, [Construction(kind="maxlid")], {}, (lo, up), [cert], HORIZON, CERT_CFG, 0,
                               log=lambda *_: None)
        c = out["candidates"][-1]
        self.assertFalse(out["degenerate"])
        self.assertEqual(float(c.upper[2][0, 0] - c.lower[2][0, 0]), 0.0)
        self.assertTrue(_inside(c.lower, lo, up) and _inside(c.upper, lo, up))


class ProjectionTests(unittest.TestCase):
    def _candidates(self):
        task, actor, theta, cert = _setup()
        cons = [Construction(kind="maxlid"), Construction(kind="soft", importance="random", lam=5.0, sign=1)]
        imps = {("current", "random"): (imp.random_importance(theta, 1), None)}
        out = build_candidates(theta, cert, cons, imps, None, [cert], HORIZON, CERT_CFG, 0, log=lambda *_: None)
        return task, actor, theta, cert, out["candidates"]

    def _ctx(self, actor):
        x = torch.tensor([[0.0, 0.5, -1.0], [1.0, 0.0, -1.0], [0.5, 0.5, -1.0]])
        cfg = _ppo_cfg()
        logits = actor(x)
        dist = torch.distributions.Categorical(logits=logits)
        a = torch.tensor([1, 2, 0])
        return StepContext(mb_idx=np.arange(3), obs=x, actions=a, old_logp=dist.log_prob(a).detach(),
                           adv=torch.tensor([1.0, -0.5, 0.3]), returns=torch.zeros(3), logits=logits, dist=dist,
                           new_logp=dist.log_prob(a), entropy=dist.entropy().mean(), actor=actor, critic=None,
                           actor_params=list(actor.parameters()), critic_params=[], cfg=cfg, rollout=None,
                           global_step=0)

    def test_every_rule_projects_into_a_verified_candidate_at_every_step(self) -> None:
        task, actor0, theta, cert, cands = self._candidates()
        self.assertEqual(len(cands), 2)
        gen = torch.Generator().manual_seed(0)
        for rule in ("largest", "closest", "best_objective", "fixed_closest", "fixed_best_objective"):
            actor = copy.deepcopy(actor0)
            hooks = RegionHooks(actor, [(c.lower, c.upper) for c in cands], rule=rule,
                                sizes=[c.meta["mean_width"] for c in cands], track_si=False, lock_after=5)
            for step in range(25):
                ctx = self._ctx(actor)
                hooks.transform_gradients(ctx)
                with torch.no_grad():
                    for p in actor.parameters():
                        p.add_(0.3 * torch.randn(p.shape, generator=gen))
                hooks.after_step(ctx)
                chosen = cands[hooks.current]
                params = list(actor.parameters())
                self.assertTrue(_inside(params, chosen.lower, chosen.upper), rule)
                # per-iterate guarantee: the greedy actions of the float32 iterate are certified
                allowed = greedy_allowed([t.double() for t in chosen.lower], [t.double() for t in chosen.upper],
                                         cert["x"])
                self.assertTrue(float32_deployment_check(actor, allowed, cert["x"])["float32_greedy_certified"])
            if rule.startswith("fixed"):  # after the warm-up the region never changes
                chosen = hooks.step_records()["chosen"]
                self.assertTrue(bool((chosen[5:] == hooks.locked).all()), rule)
                self.assertEqual(hooks.summary()["lock"]["after_steps"], 5)

    def test_closest_rule_picks_the_smallest_projection(self) -> None:
        task, actor0, theta, cert, cands = self._candidates()
        actor = copy.deepcopy(actor0)
        hooks = RegionHooks(actor, [(c.lower, c.upper) for c in cands], rule="closest", track_si=False)
        ctx = self._ctx(actor)
        hooks.transform_gradients(ctx)
        target = [u.clone() + 1.0 for u in cands[1].upper]  # just outside candidate 1's upper corner
        with torch.no_grad():
            for p, t in zip(actor.parameters(), target):
                p.copy_(t)
        dists = [sum(float(((t - t.clamp(l, u)) ** 2).sum()) for t, l, u in zip(target, c.lower, c.upper))
                 for c in cands]
        hooks.after_step(ctx)
        self.assertEqual(hooks.current, int(np.argmin(dists)))

    def test_hook_trainer_reproduces_ppo_train_with_bounds_bit_for_bit(self) -> None:
        task, actor, theta, cert = _setup()
        lower = [p.detach() - 0.02 for p in actor.parameters()]
        upper = [p.detach() + 0.02 for p in actor.parameters()]
        torch.manual_seed(7)
        _, critic = build_actor_critic(obs_dim=3, hidden=8, activation="relu")
        cfg = _ppo_cfg(steps=2048)
        a_ref, _, data_ref = ppo_train(_env(TASK), cfg, actor_warm_start=actor, critic_warm_start=critic,
                                       actor_param_bounds_l=lower, actor_param_bounds_u=upper,
                                       early_stop_eval_env=_env(TASK, shaped=False), return_training_data=True)
        out = train_task(_env(TASK), _env(TASK, shaped=False), cfg, actor, critic, boxes=[(lower, upper)],
                         rule="largest", track_si=True)
        for a, b in zip(a_ref.parameters(), out["actor"].parameters()):
            self.assertTrue(torch.equal(a, b))
        for key in ("states", "actions", "terminated", "truncated", "safe"):
            self.assertTrue(np.array_equal(np.asarray(data_ref[key]), out["training_data"][key]), key)
        self.assertGreater(out["projection"]["projected_step_fraction"], 0.0)
        self.assertTrue(all(bool(torch.isfinite(s).all()) for s in out["si"]))


class SyntheticTwoDirectionTests(unittest.TestCase):
    """theta = (W in R^{2x2}, b in R^2), logits = W x + b at the single state x = (1, 0.001). The retained task's
    certificate is a width budget symmetric in every parameter: sum of widths <= 1. The next task's objective is the
    logit gap f_0 - f_1 at x, so widening W[0, 0] is worth 1000 times widening W[0, 1]."""

    X = torch.tensor([[1.0, 0.001]], dtype=torch.float64)
    CFG = {"box_steps": 600, "box_lr": 0.05, "init_half_width": 1e-3, "max_width": 10.0, "certify_every": 10}

    def _theta(self):
        return [torch.zeros(2, 2, dtype=torch.float64), torch.zeros(2, dtype=torch.float64)]

    def _search(self, frozen=None, extra=None, checkpoint_every=None):
        theta = self._theta()
        cfg = {**self.CFG, **({"checkpoint_every": checkpoint_every} if checkpoint_every else {})}

        def total(lower, upper):
            return sum((u - l).sum() for l, u in zip(lower, upper))

        def violation(lower, upper):
            return (total(lower, upper) - 0.95).reshape(1)

        def certified(lower, upper):
            return bool(total(lower, upper) <= 1.0), None

        return _grow_box(theta, self.X, violation, certified, 1, cfg, log=lambda *_: None, frozen=frozen,
                         extra_objective=extra)

    def _gain(self, box):
        grad = [torch.tensor([[1.0, 0.001], [-1.0, -0.001]], dtype=torch.float64),
                torch.tensor([1.0, -1.0], dtype=torch.float64)]
        return linear_gain(self._theta(), box["lower"], box["upper"], grad, cap=5.0), grad

    def test_bias_and_isolation_favour_the_useful_direction(self) -> None:
        theta = self._theta()
        base = self._search()
        gain_base, grad = self._gain(base)
        widths = [(u - l) for l, u in zip(base["lower"], base["upper"])]
        self.assertAlmostEqual(float(widths[0][0, 0]), float(widths[0][0, 1]), places=3)  # symmetric MaxLID
        movable = [torch.ones_like(p, dtype=torch.bool) for p in theta]
        soft = self._search(extra=soft_objective(theta, [g.abs() for g in grad], movable, 1, 5.0, 5.0, direction=grad))
        gain_soft, _ = self._gain(soft)
        # A2: freeze the least next-task-important parameters, keep W[0,0], W[1,0] and the biases free
        frozen, _ = imp.select_by_rank([g.abs() for g in grad], movable, 2 / 6, "bottom", seed=0)
        hard = self._search(frozen=frozen)
        gain_hard, _ = self._gain(hard)
        self.assertTrue(bool((hard["upper"][0] - hard["lower"][0])[:, 1].eq(0).all()))
        self.assertGreater(gain_soft, 1.2 * gain_base)
        self.assertGreater(gain_hard, 1.2 * gain_base)
        for box in (base, soft, hard):
            self.assertLessEqual(float(sum((u - l).sum() for l, u in zip(box["lower"], box["upper"]))), 1.0)

    def test_selection_prefers_the_candidate_wide_in_the_useful_direction(self) -> None:
        theta = self._theta()
        _, grad = self._gain(self._search())
        movable = [torch.ones_like(p, dtype=torch.bool) for p in theta]
        frozen, _ = imp.select_by_rank([g.abs() for g in grad], movable, 2 / 6, "bottom", seed=0)
        boxes = [self._search(), self._search(frozen=frozen)]  # MaxLID, then the isolated box
        cands = [([l.float() for l in b["lower"]], [u.float() for u in b["upper"]]) for b in boxes]
        actor = torch.nn.Sequential(torch.nn.Linear(2, 2))
        with torch.no_grad():
            actor[0].weight.zero_()
            actor[0].bias.zero_()
        x = self.X.float()
        for rule in ("closest", "best_objective"):
            net = copy.deepcopy(actor)
            hooks = RegionHooks(net, cands, rule=rule, track_si=False)
            logits = net(x)
            dist = torch.distributions.Categorical(logits=logits)
            a = torch.tensor([0])
            ctx = StepContext(mb_idx=np.arange(1), obs=x, actions=a, old_logp=dist.log_prob(a).detach(),
                              adv=torch.tensor([1.0]), returns=torch.zeros(1), logits=logits, dist=dist,
                              new_logp=dist.log_prob(a), entropy=dist.entropy().mean(), actor=net, critic=None,
                              actor_params=list(net.parameters()), critic_params=[], cfg=_ppo_cfg(), rollout=None,
                              global_step=0)
            hooks.transform_gradients(ctx)
            with torch.no_grad():  # a proposal along the next task's gradient
                for p, g in zip(net.parameters(), grad):
                    p.add_(2.0 * g.float())
            hooks.after_step(ctx)
            self.assertEqual(hooks.current, 1, rule)


class SequenceIntegrationTests(unittest.TestCase):
    """A two-task sequence on 3x3 maps at a tiny budget, through the runner."""

    def _seq(self, nxt: dict) -> dict:
        ppo = {"total_timesteps": 2048, "eval_episodes": 2, "rollout_steps": 256, "update_epochs": 2,
               "minibatch_size": 128, "gamma": "horizon", "gae_lambda": 0.95, "clip_coef": 0.2, "ent_coef": 0.05,
               "vf_coef": 0.5, "lr": 0.003, "max_grad_norm": 0.5}
        return {"grid_size": 3, "is_slippery": True, "success_rate": 0.8, "max_episode_steps": HORIZON,
                "discount": "horizon", "tasks": [{"name": "t1", **TASK}, {"name": "t2", **nxt}], "hidden": 8,
                "activation": "relu", "train_shaped": True,
                "certified": {**{k: v for k, v in CERT_CFG.items() if k not in ("policy", "temperature",
                                                                                "guaranteed_source_reward")},
                              "confidence_delta": 0.01, "box_steps": 100},
                "ppo_first": {**ppo, "total_timesteps": 24576}, "ppo_later": {**ppo, "total_timesteps": 16384}}

    def _run(self, root: Path, nxt: dict, strategy, name: str, seed: int = 0):
        from purl.frozenlake.core.methods import continual_adaptive_lid as r
        seq = self._seq(nxt)
        if not (r.task1_cache_dir(root, name, seed) / "meta.json").exists():
            r.prepare_task1(name, seq, seed, root)
        out = root / name / strategy.name / f"seed_{seed}"
        out.mkdir(parents=True, exist_ok=True)
        return r.run_sequence(name, seq, strategy, seed, out, root), out

    def test_two_task_sequence_keeps_every_guarantee_and_no_lookahead_does_not_leak(self) -> None:
        from purl.frozenlake.core.methods import continual_adaptive_lid as r
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            multi = r.Strategy(name="multi", constructions=[
                Construction(kind="maxlid", checkpoint_every=30),
                Construction(kind="hard", importance="fisher", fraction=0.3),
                Construction(kind="soft", importance="si", lam=1.0)], selection="closest")
            res_a, out_a = self._run(root, NEXT_A, multi, "seqA")
            self.assertTrue(res_a["guarantee_holds"])
            self.assertGreater(res_a["guaranteed"][0], 0.0)  # both tasks have something to retain
            self.assertGreater(res_a["guaranteed"][1], 0.0)
            region = torch.load(out_a / "task1" / "region.pt", weights_only=False)
            self.assertGreater(len(region["candidates"]), 1)
            # every candidate (of either task) certifies every retained task, recomputed independently
            for t in (1, 2):
                reg = torch.load(out_a / f"task{t}" / "region.pt", weights_only=False)
                for c in reg["candidates"]:
                    self.assertTrue(c["meta"]["verified"])
                    self.assertTrue(all(m is None or m >= -1e-12 for m in c["meta"]["task_margins"]))
                    self.assertEqual(len(c["meta"]["task_margins"]), t)
            # no lookahead: the same task-1 region whatever the next task is (copy the cache: same task 1)
            import shutil
            shutil.copytree(r.task1_cache_dir(root, "seqA", 0), r.task1_cache_dir(root, "seqB", 0))
            _, out_b = self._run(root, NEXT_B, multi, "seqB")
            reg_b = torch.load(out_b / "task1" / "region.pt", weights_only=False)
            self.assertEqual(len(region["candidates"]), len(reg_b["candidates"]))
            for ca, cb in zip(region["candidates"], reg_b["candidates"]):
                self.assertTrue(all(torch.equal(x, y) for x, y in zip(ca["lower"] + ca["upper"],
                                                                      cb["lower"] + cb["upper"])))
            # lookahead: the task-1 region depends on the next task, and the buffer is charged to its PPO budget
            la = r.Strategy(name="la", constructions=[Construction(kind="hard", importance="gradient",
                                                                   source="lookahead", fraction=0.5)],
                            lookahead={"transitions": 256, "temperature": 1.0, "charge_to_ppo_budget": True})
            res_la, out_la = self._run(root, NEXT_A, la, "seqA")
            res_lb, out_lb = self._run(root, NEXT_B, la, "seqB")
            self.assertTrue(res_la["guarantee_holds"] and res_lb["guarantee_holds"])
            ra = torch.load(out_la / "task1" / "region.pt", weights_only=False)["candidates"][-1]
            rb = torch.load(out_lb / "task1" / "region.pt", weights_only=False)["candidates"][-1]
            self.assertFalse(all(torch.equal(x, y) for x, y in zip(ra["lower"] + ra["upper"], rb["lower"] + rb["upper"])))
            self.assertEqual(res_la["tasks"][1]["ppo_steps"], 16384 - 256)
            self.assertEqual(res_la["tasks"][1]["lookahead_transitions"], 256)
            # deterministic: the same run twice gives the same region and returns
            res_again, out_again = self._run(root, NEXT_A, dataclasses.replace(multi, name="multi2"), "seqA")
            self.assertEqual(res_again["returns"], res_a["returns"])


if __name__ == "__main__":
    unittest.main()
