"""Unit tests for the certified continual-learning pieces: boxes grown inside a region, confidence-set containment."""

from __future__ import annotations

import unittest

import torch

from purl.frozenlake.core.methods.adapt_certified import (
    certify_source,
    fisher_box_weights,
    forward,
    gap_bounds,
    greedy_allowed,
    greedy_certificate,
    icn_worst_case_ce,
    state_distribution_fisher,
)
from purl.frozenlake.core.methods.continual_certified import (
    box_certificate,
    confidence_contains_truth,
    point_certificate,
    true_task,
)
from purl.frozenlake.core.methods.source_train import build_actor_critic
from purl.frozenlake.core.methods.task_models import confidence_model

SEQ = {"is_slippery": True, "success_rate": 0.8}
TASK = {"map": ["SFF", "FHF", "FFG"], "task_num": -1.0}
HORIZON, GAMMA = 10, 0.9
CERT_CFG = {"policy": "greedy", "temperature": 1.0, "guaranteed_source_reward": None, "retain_fraction": 1.0,
            "box_steps": 100, "box_lr": 0.05, "box_margin": 0.05, "init_half_width": 1e-5, "max_width": 10.0,
            "certify_every": 10, "pad": 1e-10}


def _expected_counts(task: dict, n_per_pair: float) -> dict:
    """Counts in task_models' pooled format with every live (s, a) tried n_per_pair times at the true frequencies."""
    P = task["model"]["P"]
    n_cells = P.shape[0]
    cells = "".join(TASK["map"])
    pool = torch.zeros(n_cells, n_cells + 2, dtype=torch.float64)
    for c, ch in enumerate(cells):
        pool[c, n_cells if ch == "H" else n_cells + 1 if ch == "G" else c] = 1.0
    n = torch.zeros(n_cells + 2, 4, n_cells + 2, dtype=torch.float64)
    live = task["live"]
    n[live] = torch.einsum("sap,pq->saq", P[live], pool) * n_per_pair
    r_sum = torch.zeros_like(n)
    r_sum[..., n_cells + 1] = n[..., n_cells + 1]
    observed = torch.zeros(n_cells + 2, dtype=torch.bool)
    observed[live] = True
    return {"n": n, "r_sum": r_sum, "start": 0, "observed": observed, "nrow": 3, "ncol": 3,
            "transitions": int(n.sum())}


class ContinualCertifiedTests(unittest.TestCase):
    def test_confidence_set_contains_the_true_mdp(self) -> None:
        task = true_task(TASK, SEQ, GAMMA)
        cmodel = confidence_model(_expected_counts(task, 1e4), GAMMA, delta=0.01)
        self.assertTrue(confidence_contains_truth(cmodel, task, TASK["map"])["contains_true_mdp"])
        cmodel["P_hi"][0, 2, 1] = 0.0  # moving right from cell 0 reaches cell 1 with probability 0.8
        self.assertFalse(confidence_contains_truth(cmodel, task, TASK["map"])["transitions_inside"])

    def test_box_grown_inside_a_region_stays_inside_and_certified(self) -> None:
        task = true_task(TASK, SEQ, GAMMA)
        model, live, x = task["model"], task["live"], task["x"]
        torch.manual_seed(0)
        actor, _ = build_actor_critic(obs_dim=3, hidden=8, activation="relu")
        theta = [p.detach().double() for p in actor.parameters()]
        outer = ([p - 1e-3 for p in theta], [p + 2e-3 for p in theta])
        out = certify_source(theta, model, live, x, HORIZON, CERT_CFG, outer=outer)
        lower, upper = ([t.double() for t in b] for b in (out["lower32"], out["upper32"]))
        for l, u, ol, ou in zip(lower, upper, *outer):
            self.assertTrue(bool((l >= ol).all() and (u <= ou).all()))
        bound = greedy_certificate(model, greedy_allowed(lower, upper, x), live, HORIZON)
        self.assertGreaterEqual(bound, out["target_reward"] - 1e-12)

    def test_sampled_box_grown_inside_a_region_keeps_the_guarantee(self) -> None:
        task = true_task(TASK, SEQ, GAMMA)
        model, live, x = task["model"], task["live"], task["x"]
        torch.manual_seed(0)
        actor, _ = build_actor_critic(obs_dim=3, hidden=8, activation="relu")
        theta = [p.detach().double() for p in actor.parameters()]
        cfg = {**CERT_CFG, "policy": "sampled", "temperature": 1.0, "retain_fraction": 0.9}
        own = point_certificate(model, live, x, theta, HORIZON, cfg)
        outer = ([p - 0.5 for p in theta], [p + 0.05 for p in theta])
        out = certify_source(theta, model, live, x, HORIZON, cfg, outer=outer)
        self.assertAlmostEqual(out["target_reward"], 0.9 * own)
        for l, u, ol, ou in zip(out["lower32"], out["upper32"], *outer):
            self.assertTrue(bool((l.double() >= ol).all() and (u.double() <= ou).all()))
        bound = box_certificate(model, live, x, (out["lower32"], out["upper32"]), HORIZON, cfg)
        self.assertGreaterEqual(bound, out["target_reward"])
        self.assertLess(bound, own)

    def _box_setup(self):
        task = true_task(TASK, SEQ, GAMMA)
        torch.manual_seed(0)
        actor, _ = build_actor_critic(obs_dim=3, hidden=8, activation="relu")
        theta = [p.detach().double() for p in actor.parameters()]
        outer = ([p - 0.5 for p in theta], [p + 0.5 for p in theta])
        return task, actor, theta, outer

    def test_uniform_weights_reproduce_the_unweighted_box_exactly(self) -> None:
        task, _, theta, outer = self._box_setup()
        args = (theta, task["model"], task["live"], task["x"], HORIZON, CERT_CFG)
        plain = certify_source(*args, outer=outer)
        uniform = certify_source(*args, outer=outer, weights=[torch.ones_like(p) for p in theta])
        for a, b in zip(plain["lower32"] + plain["upper32"], uniform["lower32"] + uniform["upper32"]):
            self.assertTrue(torch.equal(a, b))

    def test_fisher_weighted_box_is_certified_and_inside_the_region(self) -> None:
        task, _, theta, outer = self._box_setup()
        model, live, x = task["model"], task["live"], task["x"]
        weights = fisher_box_weights(state_distribution_fisher(theta, x), power=1.0, floor=1.0)
        out = certify_source(theta, model, live, x, HORIZON, CERT_CFG, outer=outer, weights=weights)
        lower, upper = ([t.double() for t in b] for b in (out["lower32"], out["upper32"]))
        for l, u, ol, ou in zip(lower, upper, *outer):
            self.assertTrue(bool((l >= ol).all() and (u <= ou).all()))
        self.assertGreaterEqual(greedy_certificate(model, greedy_allowed(lower, upper, x), live, HORIZON),
                                out["target_reward"] - 1e-12)
        self.assertIn("box_weighted_objective", out["certificate"])

    def test_weights_shift_width_towards_the_heavily_weighted_parameters(self) -> None:
        task, _, theta, outer = self._box_setup()
        args = (theta, task["model"], task["live"], task["x"], HORIZON, {**CERT_CFG, "box_steps": 400})
        weights = [torch.ones_like(p) for p in theta]
        weights[2] = torch.full_like(theta[2], 100.0)  # second-layer weight matrix
        plain = certify_source(*args, outer=outer)
        weighted = certify_source(*args, outer=outer, weights=weights)
        width = lambda out: float(torch.log((out["upper32"][2] - out["lower32"][2]).double()).mean())  # noqa: E731
        rest = lambda out: float(torch.cat([torch.log((u - l).double()).reshape(-1) for i, (l, u) in  # noqa: E731
                                            enumerate(zip(out["lower32"], out["upper32"])) if i in (0, 1, 4, 5)]).mean())
        self.assertGreater(width(weighted), width(plain))
        self.assertLess(rest(weighted), rest(plain))

    def test_state_distribution_fisher_is_the_exact_categorical_fisher(self) -> None:
        _, actor, theta, _ = self._box_setup()
        states = torch.tensor([[0.0, 0.5, -1.0], [0.0, 0.5, -1.0], [1.0, 0.0, -1.0]])
        fisher = state_distribution_fisher(theta, states)
        actor = actor.double()
        expected = [torch.zeros_like(p) for p in theta]
        for s, w in ((states[0], 2 / 3), (states[2], 1 / 3)):
            log_pi = torch.log_softmax(actor(s[None].double()), -1)[0]
            for a in range(4):
                grads = torch.autograd.grad(log_pi[a], list(actor.parameters()), retain_graph=True)
                for e, g in zip(expected, grads):
                    e.add_(w * log_pi[a].exp().detach() * g ** 2)
        for f, e in zip(fisher, expected):
            torch.testing.assert_close(f, e)
        weights = fisher_box_weights(fisher, power=1.0, floor=1.0)
        flat = torch.cat([f.reshape(-1) for f in fisher])
        eps = float(flat.median()) if float(flat.median()) > 0 else float(flat.mean())
        self.assertAlmostEqual(float(torch.cat([w.reshape(-1) for w in weights]).max()), 1.0 / (float(flat.min()) + eps))
        self.assertTrue(all(torch.equal(w, torch.ones_like(w)) for w in fisher_box_weights(fisher, power=0.0)))

    def test_icn_box_is_certified_symmetric_and_inside_the_region(self) -> None:
        task, _, theta, outer = self._box_setup()
        model, live, x = task["model"], task["live"], task["x"]
        out = certify_source(theta, model, live, x, HORIZON, {**CERT_CFG, "box_growth": "icn"}, outer=outer)
        box = out["box"]
        self.assertEqual(box["growth"], "icn")
        self.assertEqual(out["certificate"]["box_growth"], "icn")
        for p, l, u, r in zip(theta, box["lower"], box["upper"], box["relevant"]):
            torch.testing.assert_close((p - l)[r], (u - p)[r], rtol=0, atol=1e-12)  # theta +- eps
        lower, upper = ([t.double() for t in b] for b in (out["lower32"], out["upper32"]))
        for l, u, ol, ou in zip(lower, upper, *outer):
            self.assertTrue(bool((l >= ol).all() and (u <= ou).all()))
        self.assertGreaterEqual(greedy_certificate(model, greedy_allowed(lower, upper, x), live, HORIZON),
                                out["target_reward"] - 1e-12)

    def test_icn_gives_zero_width_where_theta_sits_on_the_region_edge(self) -> None:
        task, _, theta, outer = self._box_setup()
        outer[0][2] = outer[0][2].clone()
        outer[0][2][0, 0] = theta[2][0, 0]  # theta on the lower edge of one second-layer weight
        out = certify_source(theta, task["model"], task["live"], task["x"], HORIZON,
                             {**CERT_CFG, "box_growth": "icn"}, outer=outer)
        self.assertEqual(float(out["box"]["upper"][2][0, 0] - out["box"]["lower"][2][0, 0]), 0.0)
        self.assertGreaterEqual(out["box"]["zero_width"], 1)

    def test_icn_bisection_fallback_returns_a_certified_box(self) -> None:
        task, _, theta, outer = self._box_setup()
        model, live, x = task["model"], task["live"], task["x"]
        out = certify_source(theta, model, live, x, HORIZON, {**CERT_CFG, "box_growth": "icn", "box_steps": 1},
                             outer=outer)
        self.assertTrue(out["certificate"]["box_icn_fallback"])
        lower, upper = ([t.double() for t in b] for b in (out["lower32"], out["upper32"]))
        self.assertGreaterEqual(greedy_certificate(model, greedy_allowed(lower, upper, x), live, HORIZON),
                                out["target_reward"] - 1e-12)
        for p, l, u in zip(theta, lower, upper):
            self.assertTrue(bool((l <= p.float().double()).all() and (p.float().double() <= u).all()))

    def test_icn_worst_case_ce_upper_bounds_the_cross_entropy_in_the_box(self) -> None:
        task, _, theta, _ = self._box_setup()
        x = task["x"]
        lower, upper = [p - 0.05 for p in theta], [p + 0.05 for p in theta]
        labels = forward(theta, x).argmax(-1)
        D_l, _ = gap_bounds(lower, upper, x)
        bound = torch.logsumexp(-D_l[torch.arange(len(labels)), labels], dim=-1)  # per cell
        self.assertAlmostEqual(float(icn_worst_case_ce(theta, x)(lower, upper)), float(bound.mean()), places=12)
        gen = torch.Generator().manual_seed(0)
        for _ in range(200):
            sample = [l + (u - l) * torch.rand(l.shape, generator=gen, dtype=l.dtype) for l, u in zip(lower, upper)]
            ce = torch.nn.functional.cross_entropy(forward(sample, x), labels, reduction="none")
            self.assertTrue(bool((ce <= bound + 1e-9).all()))

    def test_icn_sampled_box_keeps_the_guarantee(self) -> None:
        task, _, theta, outer = self._box_setup()
        model, live, x = task["model"], task["live"], task["x"]
        cfg = {**CERT_CFG, "policy": "sampled", "temperature": 1.0, "retain_fraction": 0.9, "box_growth": "icn"}
        out = certify_source(theta, model, live, x, HORIZON, cfg, outer=outer)
        self.assertEqual(out["box"]["growth"], "icn")
        self.assertGreaterEqual(box_certificate(model, live, x, (out["lower32"], out["upper32"]), HORIZON, cfg),
                                out["target_reward"])

    def test_icn_rejects_the_volume_search_options(self) -> None:
        task, _, theta, outer = self._box_setup()
        with self.assertRaises(ValueError):
            certify_source(theta, task["model"], task["live"], task["x"], HORIZON, {**CERT_CFG, "box_growth": "icn"},
                           outer=outer, weights=[torch.ones_like(p) for p in theta])

    def test_certificates_never_fall_when_the_box_shrinks(self) -> None:
        task, _, theta, _ = self._box_setup()
        model, live, x = task["model"], task["live"], task["x"]
        gen = torch.Generator().manual_seed(1)
        radius = [0.2 * torch.rand(p.shape, generator=gen, dtype=p.dtype) for p in theta]
        for cfg in (CERT_CFG, {**CERT_CFG, "policy": "sampled", "temperature": 1.0}):
            values = [box_certificate(model, live, x, ([p - s * r for p, r in zip(theta, radius)],
                                                       [p + s * r for p, r in zip(theta, radius)]), HORIZON, cfg)
                      for s in (1.0, 0.7, 0.4, 0.2, 0.1, 0.0)]  # nested boxes, largest first
            for bigger, smaller in zip(values, values[1:]):
                self.assertLessEqual(bigger, smaller + 1e-12, (cfg["policy"], values))


if __name__ == "__main__":
    unittest.main()
