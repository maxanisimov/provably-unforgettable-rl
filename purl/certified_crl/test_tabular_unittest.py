"""Unit tests for certified_crl's interval bounds and its certificates on dense tabular models."""

from __future__ import annotations

import unittest

import numpy as np
import torch
from scipy.optimize import linprog

from .bounds import greedy_allowed, probability_bounds
from .networks import check_actor, forward, to_float32_box
from .tabular import exact_return, greedy_certificate, interval_min, point_certificate


def _actor(seed: int, d_in: int = 3, hidden: int = 8, n_actions: int = 3) -> torch.nn.Sequential:
    torch.manual_seed(seed)
    return torch.nn.Sequential(torch.nn.Linear(d_in, hidden), torch.nn.ReLU(), torch.nn.Linear(hidden, hidden),
                               torch.nn.ReLU(), torch.nn.Linear(hidden, n_actions))


def _theta(actor: torch.nn.Sequential) -> list[torch.Tensor]:
    return [p.detach().double() for p in actor.parameters()]


def _chain(n: int = 5, slip: float = 0.2, gamma: float = 0.95) -> tuple[dict, torch.Tensor, torch.Tensor]:
    """Chain of n states, the last one the (terminal) goal: actions left / right / stay; the intended move happens
    with probability 1 - slip, otherwise the agent stays. Reward 1 on reaching the goal."""
    P = np.zeros((n, 3, n))
    for s in range(n):
        for a, step in enumerate((-1, 1, 0)):
            P[s, a, min(max(s + step, 0), n - 1)] += 1 - slip
            P[s, a, s] += slip
    goal = n - 1
    P[goal] = 0.0
    P[goal, :, goal] = 1.0
    reward = P[:, :, goal].copy()
    reward[goal] = 0.0
    terminal = torch.zeros(n, dtype=torch.bool)
    terminal[goal] = True
    model = {"P": torch.tensor(P), "reward": torch.tensor(reward), "terminal": terminal, "start": 0, "gamma": gamma}
    live = (~terminal).nonzero()[:, 0]
    pos = live.double() / (n - 1)
    x = torch.stack([pos, 1 - pos, torch.ones_like(pos)], -1)
    return model, live, x


class BoundsTests(unittest.TestCase):
    def setUp(self) -> None:
        self.actor = _actor(0)
        check_actor(self.actor)
        self.theta = _theta(self.actor)
        torch.manual_seed(1)
        self.x = torch.randn(40, 3, dtype=torch.float64)

    def test_point_box_allows_exactly_the_greedy_action(self) -> None:
        allowed = greedy_allowed(self.theta, self.theta, self.x)
        greedy = forward(self.theta, self.x).argmax(-1)
        self.assertTrue(torch.equal(allowed, torch.nn.functional.one_hot(greedy, 3).bool()))

    def test_greedy_allowed_contains_every_greedy_action_in_the_box(self) -> None:
        lower = [t - 0.05 for t in self.theta]
        upper = [t + 0.05 for t in self.theta]
        allowed = greedy_allowed(lower, upper, self.x)
        generator = torch.Generator().manual_seed(2)
        for _ in range(200):
            sample = [lo + (hi - lo) * torch.rand(lo.shape, generator=generator, dtype=torch.float64)
                      for lo, hi in zip(lower, upper)]
            greedy = forward(sample, self.x).argmax(-1)
            self.assertTrue(bool(allowed[torch.arange(len(self.x)), greedy].all()))

    def test_probability_bounds_contain_every_policy_in_the_box(self) -> None:
        lower = [t - 0.02 for t in self.theta]
        upper = [t + 0.02 for t in self.theta]
        lo, hi = probability_bounds(lower, upper, self.x, temperature=1.0)
        generator = torch.Generator().manual_seed(3)
        for _ in range(100):
            sample = [a + (b - a) * torch.rand(a.shape, generator=generator, dtype=torch.float64)
                      for a, b in zip(lower, upper)]
            probs = torch.softmax(forward(sample, self.x), -1)
            self.assertTrue(bool(((probs >= lo - 1e-12) & (probs <= hi + 1e-12)).all()))

    def test_float32_box_is_inside_the_float64_box(self) -> None:
        lower = [t - 0.01 for t in self.theta]
        upper = [t + 0.01 for t in self.theta]
        lower32, upper32 = to_float32_box(lower, upper)
        for lo, hi, lo32, hi32 in zip(lower, upper, lower32, upper32):
            self.assertEqual(lo32.dtype, torch.float32)
            self.assertTrue(bool((lo32.double() >= lo).all() and (hi32.double() <= hi).all()))


class TabularTests(unittest.TestCase):
    def test_interval_min_matches_a_linear_program(self) -> None:
        rng = np.random.default_rng(0)
        for _ in range(20):
            Q = rng.normal(size=6)
            lo = rng.uniform(0, 0.1, size=6)
            hi = lo + rng.uniform(0.05, 0.6, size=6)
            if hi.sum() < 1:
                continue
            lp = linprog(Q, A_eq=np.ones((1, 6)), b_eq=[1.0], bounds=list(zip(lo, hi)))
            value = float(interval_min(*(torch.tensor(v) for v in (Q, lo, hi))))
            self.assertAlmostEqual(value, lp.fun, places=9)

    def test_point_certificate_is_the_exact_return(self) -> None:
        model, live, x = _chain()
        theta = _theta(_actor(4))
        greedy = torch.nn.functional.one_hot(forward(theta, x).argmax(-1), 3).double()
        exact = exact_return(model, greedy, live, 30)
        self.assertAlmostEqual(greedy_certificate(model, greedy_allowed(theta, theta, x), live, 30), exact, places=12)
        cfg = {"policy": "greedy", "pad": 1e-10, "temperature": 1.0}
        self.assertAlmostEqual(point_certificate(model, live, x, theta, 30, cfg), exact, places=12)

    def test_wider_box_never_certifies_more(self) -> None:
        model, live, x = _chain()
        theta = _theta(_actor(5))
        values = [greedy_certificate(model, greedy_allowed([t - r for t in theta], [t + r for t in theta], x),
                                     live, 30) for r in (0.0, 0.05, 0.2, 1.0)]
        self.assertTrue(all(a >= b - 1e-12 for a, b in zip(values, values[1:])))
        everything = greedy_certificate(model, torch.ones(len(live), 3, dtype=torch.bool), live, 30)
        self.assertLessEqual(everything, values[-1] + 1e-12)


if __name__ == "__main__":
    unittest.main()
