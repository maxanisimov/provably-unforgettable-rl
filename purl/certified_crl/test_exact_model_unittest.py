"""Unit tests for certified_crl's sparse exact models, retention certificates and confidence sets."""

from __future__ import annotations

import unittest

import numpy as np
import torch

from .confidence import (
    ConfidenceModel,
    Kernel,
    confidence_set,
    exact_set,
    kl_interval,
    learned_task_spec,
    learned_upper_spec,
    possible_goals,
    reward_interval,
    robust_bound,
    robust_upper_bound,
    start_set,
)
from .exact_model import ExactTaskModel, retention_target
from .retention import certify_task, certify_task_confidence, inside, intersect, region_certificate


def _chain(n: int = 6, slip: float = 0.3, horizon: int = 30) -> ExactTaskModel:
    """Chain of n states starting at 0, the last one the goal: action 0 moves left, 1 right, each with probability
    1 - slip (otherwise the agent stays); every step before the goal costs 1."""
    P = np.zeros((n, 2, n))
    for s in range(n):
        for a, step in enumerate((-1, 1)):
            P[s, a, min(max(s + step, 0), n - 1)] += 1 - slip
            P[s, a, s] += slip
    goal = n - 1
    P[goal] = 0.0
    P[goal, :, goal] = 1.0
    terminal = np.zeros(n, dtype=bool)
    terminal[goal] = True
    mu = np.zeros(n)
    mu[0] = 1.0
    return ExactTaskModel(horizon, P_rows=P.reshape(-1, n), terminal=terminal, mu=mu, n_actions=2)


def _one_hot_inputs(m: ExactTaskModel) -> torch.Tensor:
    return torch.eye(m.n_states, dtype=torch.float64)[m.live]


class ExactModelTests(unittest.TestCase):
    def setUp(self) -> None:
        self.m = _chain()
        self.right = torch.zeros(len(self.m.live), 2, dtype=torch.float64)
        self.right[:, 1] = 1.0

    def test_policy_return_matches_a_dense_recursion(self) -> None:
        P = self.m.P.to_dense().numpy().reshape(self.m.n_states, 2, self.m.n_states)
        V = np.zeros(self.m.n_states)
        for _ in range(self.m.horizon):
            V = np.where(self.m.terminal.numpy(), 0.0, -1.0 + P[:, 1] @ V)
        self.assertAlmostEqual(self.m.policy_return(self.right), float(V[0]), places=10)

    def test_robust_value_of_one_action_is_its_return(self) -> None:
        self.assertAlmostEqual(self.m.robust_greedy_value(self.right.bool()), self.m.policy_return(self.right),
                               places=12)
        everything = self.m.robust_greedy_value(torch.ones(len(self.m.live), 2, dtype=torch.bool))
        left = 1.0 - self.right
        self.assertLessEqual(everything, min(self.m.policy_return(self.right), self.m.policy_return(left)) + 1e-12)
        self.assertGreaterEqual(everything, self.m.worst_return - 1e-12)

    def test_retention_target(self) -> None:
        self.assertAlmostEqual(retention_target(-10.0, 0.9, 20), -11.0)
        self.assertAlmostEqual(retention_target(-10.0, 0.9, 20, worst=-40.0), -13.0)
        self.assertAlmostEqual(retention_target(-10.0, 1.5, 20), -10.0)  # never above the policy's own return

    def test_certified_region_keeps_the_guarantee(self) -> None:
        x = _one_hot_inputs(self.m)
        torch.manual_seed(0)
        actor = torch.nn.Sequential(torch.nn.Linear(self.m.n_states, 16), torch.nn.ReLU(), torch.nn.Linear(16, 16),
                                    torch.nn.ReLU(), torch.nn.Linear(16, 2))
        with torch.no_grad():
            actor[-1].bias.copy_(torch.tensor([0.0, 3.0]))  # greedy: move right
        out = certify_task(actor, self.m, x, 0.9, cfg={"box_steps": 300}, log=lambda *a: None)
        region = (out["lower32"], out["upper32"])
        self.assertGreaterEqual(region_certificate(region, self.m, x), out["guaranteed"])
        self.assertTrue(inside(actor, region))
        for a, b in zip(intersect(region, region), region):
            self.assertTrue(all(torch.equal(u, v) for u, v in zip(a, b)))
        self.assertIs(intersect(None, region), region)


class ConfidenceTests(unittest.TestCase):
    def setUp(self) -> None:
        self.m = _chain()
        self.kernel = Kernel(self.m)
        self.allowed = torch.zeros(len(self.m.live), 2, dtype=torch.bool)
        self.allowed[:, 1] = True

    def test_kl_interval_contains_the_estimate_and_shrinks_with_data(self) -> None:
        p = torch.tensor([0.1, 0.5, 0.9], dtype=torch.float64)
        widths = []
        for n in (10, 100, 1000):
            lo, hi = kl_interval(p, torch.full_like(p, n), 5.0)
            self.assertTrue(bool(((lo <= p) & (p <= hi)).all()))
            widths.append(hi - lo)
        self.assertTrue(bool((widths[0] > widths[1]).all() and (widths[1] > widths[2]).all()))

    def test_exact_set_reproduces_the_known_model(self) -> None:
        bound, _ = robust_bound(self.m, exact_set(self.kernel, self.m), self.allowed, 1.0, None)
        self.assertAlmostEqual(bound, self.m.robust_greedy_value(self.allowed), places=10)

    def test_confidence_bound_is_sound_and_the_window_only_lowers_it(self) -> None:
        probs = np.full((self.m.n_states, 2), 0.5)
        counts = self.kernel.collect(probs, [20_000], seed=0)[0]
        self.assertEqual(int(counts.sum()), 20_000)
        cs = confidence_set(self.kernel, counts)
        exact, _ = robust_bound(self.m, cs, self.allowed, 1.0, None)
        windowed, _ = robust_bound(self.m, cs, self.allowed, 1.0, 1)
        self.assertLessEqual(windowed, exact + 1e-12)
        self.assertLessEqual(exact, self.m.robust_greedy_value(self.allowed) + 1e-12)

    def test_collect_with_starts_keeps_the_data(self) -> None:
        probs = np.full((self.m.n_states, 2), 0.5)
        plain = self.kernel.collect(probs, [5_000, 20_000], seed=3)
        both = self.kernel.collect(probs, [5_000, 20_000], seed=3, with_starts=True)
        for counts, (counts2, starts) in zip(plain, both):
            self.assertTrue(np.array_equal(counts, counts2))
            self.assertEqual(int(starts[1:].sum()), 0)  # every episode of the chain starts in state 0
        self.assertGreater(int(both[1][1][0]), int(both[0][1][0]))

    def test_learned_task_spec_only_lowers_the_bound(self) -> None:
        probs = np.full((self.m.n_states, 2), 0.5)
        [(counts, starts)] = self.kernel.collect(probs, [20_000], seed=0, with_starts=True)
        cs = confidence_set(self.kernel, counts)
        transitions_only, _ = robust_bound(self.m, cs, self.allowed, 1.0, None)
        same, _ = robust_bound(self.m, cs, self.allowed, 1.0, None, reward=self.m.reward, terminal=self.m.terminal)
        self.assertEqual(same, transitions_only)
        spec, stats = learned_task_spec(self.m, self.kernel, counts, starts, 0.01, 0.01)
        self.assertTrue(bool((spec["reward"] <= self.m.reward + 1e-12).all()))
        self.assertTrue(bool((spec["terminal"] <= self.m.terminal).all()))
        self.assertEqual(stats["goals_seen"], 1)
        self.assertEqual(stats["n_starts"], int(starts.sum()))
        learned, _ = robust_bound(self.m, cs, self.allowed, 1.0, None, **spec)
        self.assertLessEqual(learned, transitions_only + 1e-12)  # state 0, the start, is already the worst
        self.assertGreaterEqual(learned, self.m.worst_return - 1e-12)

    def test_start_set_contains_the_start_distribution(self) -> None:
        starts = np.array([600, 300, 100, 0, 0, 0])
        cs = start_set(starts, 10_000)
        lo = np.zeros(6)
        hi = np.full(6, float(cs["hi0"]))
        lo[cs["col"].numpy()], hi[cs["col"].numpy()] = cs["lo"].numpy(), cs["hi"].numpy()
        truth = starts / starts.sum()
        self.assertTrue(bool(((lo <= truth) & (truth <= hi)).all()))
        self.assertLess(float(cs["lo"].sum()), 1.0)

    def test_reward_interval_contains_the_mean(self) -> None:
        r = np.array([-1.0, -0.5, 0.0, -1.0])
        n_sa = np.array([10, 1000, 3, 0])
        lo, hi = reward_interval(r, n_sa, -1.0, 0.0, 1013, 0.01)
        self.assertTrue(bool(((lo <= r) & (r <= hi)).all()))
        self.assertEqual((lo[3], hi[3]), (-1.0, 0.0))  # unvisited: the whole range
        self.assertLess(hi[1] - lo[1], hi[0] - lo[0])

    def test_upper_and_lower_bounds_bracket_the_return(self) -> None:
        probs = np.full((self.m.n_states, 2), 0.5)
        [(counts, starts)] = self.kernel.collect(probs, [50_000], seed=1, with_starts=True)
        cs = confidence_set(self.kernel, counts, 0.008)
        lower_spec, _ = learned_task_spec(self.m, self.kernel, counts, starts, 0.001, 0.001)
        upper_spec = learned_upper_spec(self.m, self.kernel, counts, starts, 0.001, 0.001)
        lower, _ = robust_bound(self.m, cs, self.allowed, 1.0, None, **lower_spec)
        upper, _ = robust_upper_bound(self.m, cs, self.allowed, 1.0, None, **upper_spec)
        exact = self.m.robust_greedy_value(self.allowed)
        self.assertLessEqual(lower, exact + 1e-12)
        self.assertLessEqual(exact, upper + 1e-12)
        self.assertLess(lower, upper)
        goals = possible_goals(self.kernel, counts, starts, self.m.terminal)
        self.assertTrue(bool((self.m.terminal <= goals).all()))  # every true goal stays possible
        self.assertFalse(bool(goals[0]))  # the start state was acted in

    def test_certify_task_confidence_keeps_the_guarantee_on_the_true_model(self) -> None:
        torch.manual_seed(0)
        actor = torch.nn.Sequential(torch.nn.Linear(self.m.n_states, 16), torch.nn.ReLU(), torch.nn.Linear(16, 16),
                                    torch.nn.ReLU(), torch.nn.Linear(16, 2))
        with torch.no_grad():
            actor[-1].bias.copy_(torch.tensor([0.0, 3.0]))  # greedy: move right
        probs = np.full((self.m.n_states, 2), 0.5)
        [(counts, starts)] = self.kernel.collect(probs, [200_000], seed=2, with_starts=True)
        conf = ConfidenceModel(self.m, self.kernel, counts, starts, None)
        x = torch.eye(self.m.n_states, dtype=torch.float64)[conf.live]
        out = certify_task_confidence(actor, conf, x, 0.9, cfg={"box_steps": 300}, log=lambda *a: None)
        region = (out["lower32"], out["upper32"])
        self.assertTrue(inside(actor, region))
        self.assertGreaterEqual(region_certificate(region, conf, x), out["guaranteed"])
        self.assertGreaterEqual(out["record"]["certified_return"], out["guaranteed"])
        x_true = _one_hot_inputs(self.m)
        self.assertGreaterEqual(region_certificate(region, self.m, x_true), out["guaranteed"])

    def test_certify_task_confidence_shrinks_a_box_that_fails(self) -> None:
        class FailsTheGrownBox(ConfidenceModel):  # the first box certificate (after the actor's own value) fails
            calls = 0

            def robust_greedy_value(self, allowed_live):
                self.calls += 1
                return -1e9 if self.calls == 2 else super().robust_greedy_value(allowed_live)

        torch.manual_seed(0)
        actor = torch.nn.Sequential(torch.nn.Linear(self.m.n_states, 16), torch.nn.ReLU(), torch.nn.Linear(16, 16),
                                    torch.nn.ReLU(), torch.nn.Linear(16, 2))
        with torch.no_grad():
            actor[-1].bias.copy_(torch.tensor([0.0, 0.3]))  # greedy: move right, by a small margin
        probs = np.full((self.m.n_states, 2), 0.5)
        [(counts, starts)] = self.kernel.collect(probs, [200_000], seed=2, with_starts=True)
        conf = FailsTheGrownBox(self.m, self.kernel, counts, starts, None)
        x = torch.eye(self.m.n_states, dtype=torch.float64)[conf.live]
        out = certify_task_confidence(actor, conf, x, 0.5, cfg={"box_steps": 300}, log=lambda *a: None)
        self.assertLess(out["record"]["shrink_scale"], 1.0)
        self.assertGreater(len(out["record"]["confidence_checks"]), 1)
        self.assertTrue(inside(actor, (out["lower32"], out["upper32"])))
        self.assertGreaterEqual(region_certificate((out["lower32"], out["upper32"]), conf, x), out["guaranteed"])


if __name__ == "__main__":
    unittest.main()
