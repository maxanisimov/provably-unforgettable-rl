"""Unit tests: interval arithmetic, transition bounds, softmax bounds, LP, Bellman margins.

Run from the repository root:
    python -m unittest discover -s purl/bellman_certificate/tests -t .
"""

from __future__ import annotations

import math
import unittest

import numpy as np

from purl.bellman_certificate import bellman, correction, lp, verify
from purl.bellman_certificate import interval as iv
from purl.bellman_certificate import mountain_car as mc
from purl.bellman_certificate.networks import (
    MLP,
    ParamBox,
    ibp,
    ibp_input_gradient,
    lift_to_task_id,
    logit_gap_bounds,
    policy_prob_bounds,
    policy_probs,
    softmax_bounds_from_gaps,
)


def random_mlp(rng, sizes=(2, 32, 32, 1), scale=1.0, center=mc.CENTER, width=mc.HALF_WIDTH):
    ws = [rng.normal(0, scale / np.sqrt(a), (b, a)) for a, b in zip(sizes[:-1], sizes[1:])]
    bs = [rng.normal(0, 0.3, b) for b in sizes[1:]]
    return MLP(ws, bs, np.array(center, float), np.array(width, float))


def float32_mlp(net: MLP) -> MLP:
    """Round all parameters to float32 values (as an exported SB3 policy has)."""
    f = lambda a: a.astype(np.float32).astype(np.float64)  # noqa: E731
    return MLP([f(w) for w in net.weights], [f(b) for b in net.biases],
               f(net.in_center), f(net.in_scale))


def random_boxes(rng, n, max_w=(0.05, 0.005)):
    c = rng.uniform(mc.STATE_LOW, mc.STATE_HIGH, size=(n, 2))
    w = rng.uniform(0, 1, size=(n, 2)) * np.array(max_w)
    lo = np.clip(c - w, mc.STATE_LOW, mc.STATE_HIGH)
    hi = np.clip(c + w, mc.STATE_LOW, mc.STATE_HIGH)
    return lo, hi


def sample_in(rng, lo, hi, k):
    u = rng.uniform(size=(k,) + lo.shape)
    return lo + u * (hi - lo)


class TestInterval(unittest.TestCase):
    def setUp(self):
        self.rng = np.random.default_rng(0)

    def test_directed_rounding(self):
        a = np.float64(0.1)
        b = np.float64(0.2)
        lo, hi = iv.add(a, a, b, b)
        self.assertLess(lo, hi)
        from fractions import Fraction

        exact = Fraction(0.1) + Fraction(0.2)
        self.assertLessEqual(Fraction(float(lo)), exact)
        self.assertGreaterEqual(Fraction(float(hi)), exact)

    def test_mul_encloses(self):
        al = self.rng.normal(size=1000)
        ah = al + self.rng.uniform(0, 2, 1000)
        bl = self.rng.normal(size=1000)
        bh = bl + self.rng.uniform(0, 2, 1000)
        lo, hi = iv.mul(al, ah, bl, bh)
        for _ in range(20):
            a = al + self.rng.uniform(size=1000) * (ah - al)
            b = bl + self.rng.uniform(size=1000) * (bh - bl)
            self.assertTrue(np.all((a * b >= lo) & (a * b <= hi)))

    def test_cos_sin_enclose_including_extrema(self):
        tl = self.rng.uniform(-4.0, 2.0, 5000)
        th = tl + self.rng.uniform(0, 1.5, 5000)
        tl = np.concatenate([tl, [-math.pi - 0.1, -0.1, -3.6, 1.5]])
        th = np.concatenate([th, [-math.pi + 0.1, 0.1, -3.5, 1.8]])
        cl, ch = iv.cos_interval(tl, th)
        sl, sh = iv.sin_interval(tl, th)
        t = tl[None] + np.linspace(0, 1, 401)[:, None] * (th - tl)[None]
        self.assertTrue(np.all(np.cos(t) >= cl) and np.all(np.cos(t) <= ch))
        self.assertTrue(np.all(np.sin(t) >= sl) and np.all(np.sin(t) <= sh))
        # extrema are detected
        self.assertEqual(cl[-4], -1.0)
        self.assertEqual(ch[-3], 1.0)
        # tightness away from extrema
        self.assertLess(ch[-2] - cl[-2], abs(math.cos(-3.6) - math.cos(-3.5)) + 1e-12)

    def test_interval_affine_point_and_interval_weights(self):
        n_in, n_out, n = 7, 5, 300
        w = self.rng.normal(size=(n_out, n_in))
        b = self.rng.normal(size=n_out)
        r = self.rng.uniform(0, 0.2, size=(n_out, n_in))
        for nonneg in (False, True):
            lo = self.rng.uniform(0 if nonneg else -1, 1, size=(n, n_in))
            hi = lo + self.rng.uniform(0, 0.5, size=(n, n_in))
            ol, oh = iv.interval_affine(lo, hi, w - r, w + r, b - 0.1, b + 0.1, nonneg)
            for _ in range(30):
                x = sample_in(self.rng, lo, hi, 1)[0]
                ww = w + self.rng.uniform(-1, 1, size=w.shape) * r
                bb = b + self.rng.uniform(-0.1, 0.1, size=b.shape)
                y = x @ ww.T + bb
                self.assertTrue(np.all((y >= ol) & (y <= oh)))
            # vertices attain the bound (exact interval product): check tightness
            self.assertTrue(np.all(oh - ol >= 0))

    def test_ibp_and_gradient_enclosure(self):
        net = random_mlp(self.rng)
        lo, hi = random_boxes(self.rng, 400)
        ol, oh, pre = ibp(net, lo, hi)
        gl, gh = ibp_input_gradient(net, pre, lo, hi)
        pts = sample_in(self.rng, lo, hi, 50)
        eps = 1e-7
        for p in pts:
            y = net.forward(p)[:, 0]
            self.assertTrue(np.all((y >= ol[:, 0]) & (y <= oh[:, 0])))
            for j in range(2):
                h = eps * mc.HALF_WIDTH[j]
                q = p.copy()
                q[:, j] += h
                fd = (net.forward(q)[:, 0] - y) / h
                inside = (q[:, j] <= hi[:, j])
                tol = 1e-4 * (1 + np.abs(fd))
                ok = (fd >= gl[:, j] - tol) & (fd <= gh[:, j] + tol)
                self.assertTrue(np.all(ok | ~inside))

    def test_energy_feature_ibp_and_gradient(self):
        net = random_mlp(self.rng, sizes=(3, 32, 32, 1))
        net.energy = True
        lo, hi = random_boxes(self.rng, 400)
        ol, oh, pre = ibp(net, lo, hi)
        gl, gh = ibp_input_gradient(net, pre, lo, hi)
        for p in sample_in(self.rng, lo, hi, 40):
            y = net.forward(p)[:, 0]
            self.assertTrue(np.all((y >= ol[:, 0]) & (y <= oh[:, 0])))
            for j, h in ((0, 1e-7), (1, 1e-9)):
                q = p.copy()
                q[:, j] += h
                fd = (net.forward(q)[:, 0] - y) / h
                inside = q[:, j] <= hi[:, j]
                tol = 1e-3 * (1 + np.abs(fd))
                ok = (fd >= gl[:, j] - tol) & (fd <= gh[:, j] + tol)
                self.assertTrue(np.all(ok | ~inside))

    def test_param_box_ibp_encloses_sampled_networks(self):
        net = random_mlp(self.rng, sizes=(2, 16, 16, 3))
        pbox = ParamBox.around(net, 0.02)
        lo, hi = random_boxes(self.rng, 200)
        ol, oh, _ = ibp(net, lo, hi, pbox=pbox)
        for _ in range(30):
            sampled = pbox.sample(self.rng, net)
            x = sample_in(self.rng, lo, hi, 1)[0]
            y = sampled.forward(x)
            self.assertTrue(np.all((y >= ol) & (y <= oh)))


class TestTransitions(unittest.TestCase):
    def setUp(self):
        self.rng = np.random.default_rng(1)

    def test_replica_matches_gymnasium_bitwise(self):
        import gymnasium as gym

        env = gym.make("MountainCar-v0").unwrapped
        for ep in range(5):
            env.reset(seed=ep)
            x, v = env.state
            for t in range(300):
                a = int(self.rng.integers(3))
                _, _, term, _, _ = env.step(a)
                x, v, done = mc.step(x, v, a, exact_libm=True)
                self.assertEqual(float(x), float(env.state[0]))
                self.assertEqual(float(v), float(env.state[1]))
                self.assertEqual(bool(done), term)
                if term:
                    break

    def _check_enclosure(self, lo, hi, n_samples=40):
        for a in range(3):
            sb = mc.successor_bounds(lo[:, 0], hi[:, 0], lo[:, 1], hi[:, 1], a)
            for p in sample_in(self.rng, lo, hi, n_samples):
                x2, v2, done = mc.step(p[:, 0], p[:, 1], a)
                reset = (x2 == mc.MIN_POS) & (v2 == 0) & sb.reset_possible
                in_box = ((x2 >= sb.x2[0]) & (x2 <= sb.x2[1]) & (v2 >= sb.v2[0])
                          & (v2 <= sb.v2[1]) & sb.box_valid)
                self.assertTrue(np.all(in_box | reset))
                self.assertTrue(np.all(~done | sb.term_possible))
                self.assertTrue(np.all(done | ~sb.term_certain | reset))

    def test_successor_enclosure_random_boxes(self):
        lo, hi = random_boxes(self.rng, 3000, max_w=(0.1, 0.01))
        self._check_enclosure(lo, hi)

    def test_successor_enclosure_edges(self):
        # left wall (reset), right wall, speed limits, goal boundary
        lo = np.array([[-1.2, -0.07], [-1.2, -0.01], [0.49, 0.0], [0.55, 0.06],
                       [-0.6, 0.069], [0.45, -0.01], [-1.19, -0.07]])
        hi = np.array([[-1.15, -0.05], [-1.1, 0.01], [0.6, 0.02], [0.6, 0.07],
                       [-0.4, 0.07], [0.52, 0.01], [-1.18, -0.06]])
        self._check_enclosure(lo, hi, n_samples=500)
        sb = mc.successor_bounds(lo[:1, 0], hi[:1, 0], lo[:1, 1], hi[:1, 1], 0)
        self.assertTrue(sb.reset_possible[0])

    def test_jacobian_encloses_finite_differences(self):
        lo, hi = random_boxes(self.rng, 2000, max_w=(0.05, 0.005))
        for a in range(3):
            sb = mc.successor_bounds(lo[:, 0], hi[:, 0], lo[:, 1], hi[:, 1], a)
            J = mc.jacobian_bounds(sb)
            ok = sb.box_valid & ~sb.reset_possible
            p = sample_in(self.rng, lo, hi, 1)[0]
            for j, h in ((0, 1e-7), (1, 1e-9)):
                q = p.copy()
                q[:, j] += h
                inside = q[:, j] <= hi[:, j]
                x0, v0, _ = mc.step(p[:, 0], p[:, 1], a)
                x1, v1, _ = mc.step(q[:, 0], q[:, 1], a)
                dx, dv = (x1 - x0) / h, (v1 - v0) / h
                jx = J[0] if j == 0 else J[1]
                jv = J[2] if j == 0 else J[3]
                tol = 1e-5
                okx = (dx >= jx[0] - tol) & (dx <= jx[1] + tol)
                okv = (dv >= jv[0] - tol) & (dv <= jv[1] + tol)
                self.assertTrue(np.all((okx & okv) | ~ok | ~inside))

    def test_nonterminal_part(self):
        xl, xh, vl, vh, empty = mc.nonterminal_part(
            np.array([0.4, 0.55, 0.55, 0.4]), np.array([0.6, 0.6, 0.6, 0.6]),
            np.array([0.0, 0.0, -0.01, -0.01]), np.array([0.01, 0.01, 0.01, 0.01]))
        self.assertEqual(xh[0], 0.5)
        self.assertTrue(empty[1])
        self.assertEqual(vh[2], 0.0)
        self.assertEqual(xh[3], 0.6)  # straddles both edges: unchanged superset


class TestSoftmaxBounds(unittest.TestCase):
    def setUp(self):
        self.rng = np.random.default_rng(2)

    def test_gap_softmax_bounds_enclose(self):
        glo = self.rng.normal(0, 3, size=(500, 3, 3))
        ghi = glo + self.rng.uniform(0, 2, size=(500, 3, 3))
        # make the gaps antisymmetric-consistent: sample logits and check
        pl, pu = softmax_bounds_from_gaps(glo, ghi)
        self.assertTrue(np.all(pl <= pu))
        net = random_mlp(self.rng, sizes=(2, 32, 32, 3), scale=3.0)
        net = float32_mlp(net)
        lo, hi = random_boxes(self.rng, 500)
        pl, pu = policy_prob_bounds(net, lo, hi, float32=True)
        self.assertTrue(np.all(pl.sum(1) <= 1 + 1e-12) and np.all(pu.sum(1) >= 1 - 1e-12))
        for p in sample_in(self.rng, lo, hi, 50):
            probs32 = policy_probs(net, p)  # float32 pipeline
            exact = _softmax64(net, p)
            for probs in (probs32, exact):
                self.assertTrue(np.all((probs >= pl - 1e-6) & (probs <= pu + 1e-6)))
            self.assertTrue(np.all((exact >= pl) & (exact <= pu)))

    def test_point_bounds_are_tight(self):
        net = float32_mlp(random_mlp(self.rng, sizes=(2, 32, 32, 3), scale=2.0))
        p = self.rng.uniform(mc.STATE_LOW, mc.STATE_HIGH, size=(200, 2))
        pl, pu = policy_prob_bounds(net, p, p, float32=False)
        self.assertLess(np.max(pu - pl), 1e-12)
        pl32, pu32 = policy_prob_bounds(net, p, p, float32=True)
        self.assertLess(np.max(pu32 - pl32), 1e-3)  # float32 rounding allowance

    def test_param_box_probability_bounds(self):
        net = float32_mlp(random_mlp(self.rng, sizes=(2, 32, 32, 3), scale=2.0))
        pbox = ParamBox.around(net, 0.01)
        lo, hi = random_boxes(self.rng, 200)
        pl, pu = policy_prob_bounds(net, lo, hi, pbox=pbox)
        for _ in range(20):
            sampled = pbox.sample(self.rng, net)
            x = sample_in(self.rng, lo, hi, 1)[0]
            pr = _softmax64(sampled, x)
            self.assertTrue(np.all((pr >= pl) & (pr <= pu)))

    def test_gap_bounds_antisymmetry(self):
        net = float32_mlp(random_mlp(self.rng, sizes=(2, 32, 32, 3)))
        lo, hi = random_boxes(self.rng, 100)
        glo, ghi = logit_gap_bounds(net, lo, hi, float32=False)
        np.testing.assert_allclose(glo, -np.transpose(ghi, (0, 2, 1)), atol=1e-9)


def _softmax64(net, s):
    obs = np.asarray(s, dtype=np.float32).astype(np.float64)
    z = net.forward(obs)
    z = z - z.max(1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(1, keepdims=True)


class TestLP(unittest.TestCase):
    def setUp(self):
        self.rng = np.random.default_rng(3)

    def _random_instance(self, n):
        p = self.rng.dirichlet(np.ones(3), size=n)
        pl = np.clip(p - self.rng.uniform(0, 0.3, (n, 3)), 0, 1)
        pu = np.clip(p + self.rng.uniform(0, 0.3, (n, 3)), 0, 1)
        q = self.rng.normal(0, 5, (n, 3))
        return pl, pu, q

    def test_greedy_matches_scipy(self):
        from scipy.optimize import linprog

        pl, pu, q = self._random_instance(200)
        val, p = lp.greedy_min(pl, pu, q)
        np.testing.assert_allclose(p.sum(1), 1.0, atol=1e-12)
        for i in range(200):
            res = linprog(q[i], A_eq=np.ones((1, 3)), b_eq=[1.0],
                          bounds=list(zip(pl[i], pu[i])), method="highs")
            self.assertAlmostEqual(res.fun, val[i], places=9)

    def test_certified_min_is_tight_lower_bound(self):
        pl, pu, q = self._random_instance(2000)
        val, _ = lp.greedy_min(pl, pu, q)
        lb = lp.certified_min(pl, pu, q)
        ub = lp.certified_max(pl, pu, -q)  # max of -q = -min of q
        self.assertTrue(np.all(lb <= val))
        self.assertTrue(np.all(val - lb < 1e-12 * (1 + np.abs(val))))
        self.assertTrue(np.all(np.abs(-ub - val) < 1e-12 * (1 + np.abs(val))))
        # every feasible random p is above the bound
        for _ in range(50):
            p = pl + self.rng.uniform(size=pl.shape) * (pu - pl)
            # project onto sum=1 within the box where possible
            p = p / p.sum(1, keepdims=True)
            feas = np.all((p >= pl) & (p <= pu), axis=1)
            self.assertTrue(np.all(((p * q).sum(1) >= lb) | ~feas))

    def test_degenerate_point_box(self):
        p = np.array([[0.2, 0.3, 0.5]])
        q = np.array([[1.0, -2.0, 4.0]])
        lb = lp.certified_min(p, p, q)
        self.assertAlmostEqual(lb[0], float((p * q).sum()), places=12)


class TestBellmanBounds(unittest.TestCase):
    def setUp(self):
        self.rng = np.random.default_rng(4)
        cert = random_mlp(self.rng, sizes=(2, 32, 32, 1), scale=1.0)
        cert.weights[-1] = cert.weights[-1] * 10.0
        cert.biases[-1] = cert.biases[-1] - 50.0
        self.cert = cert
        self.policy = float32_mlp(random_mlp(self.rng, sizes=(2, 32, 32, 3), scale=3.0))

    def test_env_bounds_enclose_q_and_b(self):
        lo, hi = random_boxes(self.rng, 1500, max_w=(0.03, 0.003))
        boxes = np.stack([lo[:, 0], hi[:, 0], lo[:, 1], hi[:, 1]], axis=1)
        eb = bellman.env_bounds(self.cert, boxes, mean_value=True)
        self.assertTrue(np.all(eb.d_lo >= eb.d_lo_ibp))
        for p in sample_in(self.rng, lo, hi, 40):
            b = self.cert.forward(p)[:, 0]
            self.assertTrue(np.all((b >= eb.b_lo) & (b <= eb.b_hi)))
            for a in range(3):
                x2, v2, done = mc.step(p[:, 0], p[:, 1], a)
                bn = self.cert.forward(np.stack([x2, v2], 1))[:, 0]
                q = -1.0 + mc.GAMMA * np.where(done, 0.0, bn)
                self.assertTrue(np.all(q >= eb.q_lo[:, a]))
                self.assertTrue(np.all(q <= eb.q_hi[:, a]))
                self.assertTrue(np.all(q - b >= eb.d_lo[:, a]))

    def test_margin_lower_bound_holds_at_sampled_states(self):
        lo, hi = random_boxes(self.rng, 1500, max_w=(0.03, 0.003))
        boxes = np.stack([lo[:, 0], hi[:, 0], lo[:, 1], hi[:, 1]], axis=1)
        eb = bellman.env_bounds(self.cert, boxes)
        pl, pu = policy_prob_bounds(self.policy, lo, hi)
        m_lo = bellman.margin_lower(eb, pl, pu)
        m_lo_ibp = bellman.margin_lower(eb, pl, pu, use_mean_value=False)
        self.assertTrue(np.all(m_lo >= m_lo_ibp))
        for p in sample_in(self.rng, lo, hi, 40):
            m = bellman.empirical_margin(self.cert, self.policy, p,
                                         probs=_softmax64(self.policy, p))
            nonterm = ~mc.is_terminal(p[:, 0], p[:, 1])
            self.assertTrue(np.all((m >= m_lo - 1e-9) | ~nonterm))

    def test_point_upper_bound(self):
        pts = self.rng.uniform(mc.STATE_LOW, mc.STATE_HIGH, size=(500, 2))
        pts = pts[~mc.is_terminal(pts[:, 0], pts[:, 1])]
        m_hi = bellman.margin_upper_point(self.cert, self.policy, pts)
        m = bellman.empirical_margin(self.cert, self.policy, pts,
                                     probs=_softmax64(self.policy, pts))
        self.assertTrue(np.all(m <= m_hi + 1e-9))
        self.assertLess(np.max(m_hi - m), 1e-3)

    def test_env_bounds_with_energy_certificate(self):
        cert = random_mlp(self.rng, sizes=(3, 32, 32, 1))
        cert.energy = True
        cert.weights[-1] = cert.weights[-1] * 10.0
        cert.biases[-1] = cert.biases[-1] - 50.0
        lo, hi = random_boxes(self.rng, 1500, max_w=(0.03, 0.003))
        boxes = np.stack([lo[:, 0], hi[:, 0], lo[:, 1], hi[:, 1]], axis=1)
        eb = bellman.env_bounds(cert, boxes, mean_value=True)
        for p in sample_in(self.rng, lo, hi, 30):
            b = cert.forward(p)[:, 0]
            for a in range(3):
                x2, v2, done = mc.step(p[:, 0], p[:, 1], a)
                bn = cert.forward(np.stack([x2, v2], 1))[:, 0]
                q = -1.0 + mc.GAMMA * np.where(done, 0.0, bn)
                self.assertTrue(np.all(q - b >= eb.d_lo[:, a]))

    def test_mean_value_is_tighter_on_small_boxes(self):
        lo, hi = random_boxes(self.rng, 2000, max_w=(0.002, 0.0002))
        boxes = np.stack([lo[:, 0], hi[:, 0], lo[:, 1], hi[:, 1]], axis=1)
        eb = bellman.env_bounds(self.cert, boxes, mean_value=True)
        gain = (eb.d_lo - eb.d_lo_ibp)[np.isfinite(eb.d_lo_ibp)]
        self.assertGreater(np.median(gain), 0.0)


class TestPiecewiseCorrection(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(6)
        cert = random_mlp(rng, sizes=(2, 16, 16, 1))
        cert.weights[-1] = cert.weights[-1] * 10.0
        cert.biases[-1] = cert.biases[-1] - 50.0
        self.cert = cert
        self.policy = float32_mlp(random_mlp(rng, sizes=(2, 16, 16, 3), scale=3.0))
        self.rng = rng

    def _states(self, adaptive):
        ver = verify.Verifier(self.cert, self.policy)
        if adaptive:
            return verify.certify_adaptive(ver, verify.uniform_boxes(20, 20), [5.0, 2.0],
                                           max_boxes=4000, verbose=False)
        b = verify.uniform_boxes(60, 60)
        st = verify.evaluate(ver, b)
        st.tree = verify.Tree(b, (60, 60))
        st.node = np.arange(b.shape[0])
        return st

    def test_graph_contains_every_successor(self):
        for adaptive in (True, False):
            st = self._states(adaptive)
            g = correction.build_graph(st)
            k = self.rng.integers(0, st.n, 1500)
            bx = st.boxes[k]
            s = sample_in(self.rng, bx[:, [0, 2]], bx[:, [1, 3]], 1)[0]
            s[::5, 0] = bx[::5, 1]  # boundary cases
            s[::7, 1] = bx[::7, 2]
            for a in range(3):
                x2, v2, done = mc.step(s[:, 0], s[:, 1], a)
                for r in np.flatnonzero(~done):
                    nb = g["indices"][a][g["indptr"][a][k[r]]:g["indptr"][a][k[r] + 1]]
                    if g["reset"][k[r], a]:
                        nb = np.concatenate([nb, g["reset_leaves"]])
                    b = st.boxes[nb]
                    self.assertTrue(np.any((b[:, 0] <= x2[r]) & (x2[r] <= b[:, 1])
                                           & (b[:, 2] <= v2[r]) & (v2[r] <= b[:, 3])))

    def test_corrected_certificate_satisfies_bellman_inequality(self):
        st = self._states(False)
        g = correction.build_graph(st)
        c, _ = correction.solve_correction(st, g, max_iter=400)
        st.tree.index_leaves(st.node)
        uniform = st.eta_cert() / (1 - mc.GAMMA)
        self.assertTrue(np.all(c <= uniform + 1e-9))

        def region_of(p):
            qi, leaf = st.tree.query(np.stack([p[:, 0], p[:, 0], p[:, 1], p[:, 1]], 1))
            cmax = np.full(p.shape[0], -np.inf)
            np.maximum.at(cmax, qi, c[leaf])  # worst-case assignment on shared boundaries
            cmin = np.full(p.shape[0], np.inf)
            np.minimum.at(cmin, qi, c[leaf])
            return cmin, cmax

        pts = sample_in(self.rng, st.boxes[:, [0, 2]], st.boxes[:, [1, 3]], 1)[0]
        pts = pts[~mc.is_terminal(pts[:, 0], pts[:, 1])][:20000]
        # On shared region boundaries any assignment of c is allowed; check the most
        # demanding one: smallest c on the left-hand side, largest c at the successors.
        c_s_min, _ = region_of(pts)
        probs = _softmax64(self.policy, pts)
        lhs = self.cert.forward(pts)[:, 0] - c_s_min
        rhs = np.zeros(pts.shape[0])
        for a in range(3):
            x2, v2, done = mc.step(pts[:, 0], pts[:, 1], a)
            _, c_n = region_of(np.stack([x2, v2], 1))
            bn = self.cert.forward(np.stack([x2, v2], 1))[:, 0] - np.where(done, 0.0, c_n)
            rhs += probs[:, a] * (-1.0 + mc.GAMMA * np.where(done, 0.0, bn))
        self.assertTrue(np.all(lhs <= rhs + 1e-9))


class TestTaskIdPolicies(unittest.TestCase):
    def setUp(self):
        self.rng = np.random.default_rng(7)
        self.base = float32_mlp(random_mlp(self.rng, sizes=(2, 32, 32, 3), scale=2.0))
        net = float32_mlp(random_mlp(self.rng, sizes=(5, 32, 32, 3), scale=2.0))
        self.tnet = MLP(net.weights, net.biases, net.in_center, net.in_scale, n_tasks=3)

    def test_lift_is_exact_in_float64_and_float32(self):
        lifted = lift_to_task_id(self.base, n_tasks=3, task=0)
        s = self.rng.uniform(mc.STATE_LOW, mc.STATE_HIGH, size=(2000, 2))
        np.testing.assert_array_equal(lifted.forward(s), self.base.forward(s))
        np.testing.assert_array_equal(policy_probs(lifted, s), policy_probs(self.base, s))
        lo, hi = random_boxes(self.rng, 300)
        a = policy_prob_bounds(self.base, lo, hi)
        b = policy_prob_bounds(lifted, lo, hi)
        self.assertTrue(np.all(b[0] <= a[0] + 1e-6) and np.all(b[1] >= a[1] - 1e-6))

    def test_bounds_contain_probabilities_for_every_task(self):
        lo, hi = random_boxes(self.rng, 300)
        for k in range(3):
            net = self.tnet.for_task(k)
            pl, pu = policy_prob_bounds(net, lo, hi)
            for p in sample_in(self.rng, lo, hi, 20):
                pr = _softmax64(net, p)
                self.assertTrue(np.all((pr >= pl) & (pr <= pu)))
                self.assertTrue(np.all((policy_probs(net, p) >= pl - 1e-6)
                                       & (policy_probs(net, p) <= pu + 1e-6)))

    def test_inactive_task_columns_do_not_affect_a_task(self):
        net = self.tnet.for_task(0)
        theta = net.flat_params()
        r = np.full(theta.size, 1e-3)
        w1 = net.weights[0]
        cols = np.zeros(w1.shape, bool)
        cols[:, 3:] = True  # task-2 and task-3 columns: wide boxes
        r[: w1.size][cols.ravel()] = 1e3
        lo, hi = random_boxes(self.rng, 200)
        pl, pu = policy_prob_bounds(net, lo, hi, pbox=ParamBox.around(net, r))
        r2 = r.copy()
        r2[: w1.size][cols.ravel()] = 0.0
        pl2, pu2 = policy_prob_bounds(net, lo, hi, pbox=ParamBox.around(net, r2))
        self.assertTrue(np.all(np.isfinite(pl)) and np.all(np.isfinite(pu)))
        np.testing.assert_allclose(pl, pl2, atol=1e-9)
        np.testing.assert_allclose(pu, pu2, atol=1e-9)

    def test_save_load_and_sb3_export(self):
        import os
        import tempfile

        import torch
        from stable_baselines3 import PPO

        from purl.bellman_certificate.sb3_policy import (
            export_policy,
            policy_kwargs,
            sb3_action_probs,
        )
        from purl.discrete_state_envs.mountain_car import continuous_tasks

        torch.set_num_threads(1)
        env = continuous_tasks.make_continuous_task("left_hill")
        model = PPO("MlpPolicy", env, policy_kwargs=policy_kwargs(), n_steps=64, seed=0,
                    device="cpu")
        net = export_policy(model).for_task(1)
        self.assertEqual(net.n_tasks, 3)
        s = self.rng.uniform(mc.STATE_LOW, mc.STATE_HIGH, size=(500, 2))
        obs = np.concatenate([s, np.tile([0.0, 1.0, 0.0], (500, 1))], 1)
        np.testing.assert_allclose(policy_probs(net, s), sb3_action_probs(model, obs), atol=2e-7)
        with tempfile.TemporaryDirectory() as d:
            net.save(os.path.join(d, "p.npz"))
            back = MLP.load(os.path.join(d, "p.npz"))
        self.assertEqual((back.n_tasks, back.task), (3, 1))
        np.testing.assert_array_equal(back.forward(s), net.forward(s))


class TestTaskRollouts(unittest.TestCase):
    """The vectorised task rollouts match the Gymnasium task environments."""

    def test_valley_park_replica_matches_gymnasium(self):
        from purl.bellman_certificate.policy_gradient import TASK_GOALS
        from purl.discrete_state_envs.mountain_car import continuous_tasks as ct

        rng = np.random.default_rng(8)
        for task, env_id in (("valley_park", ct.VALLEY_PARK_ID), ("left_hill", ct.LEFT_HILL_ID)):
            env = ct.make_continuous_task(task, max_episode_steps=None)
            for ep in range(3):
                env.reset(seed=ep)
                x, v = env.unwrapped.state
                for _ in range(400):
                    a = int(rng.integers(3)) if rng.random() < 0.5 else (0 if v > 0 else 2)
                    _, _, term, _, _ = env.step(a)
                    x, v, done_right = mc.step(x, v, a, exact_libm=True)
                    self.assertEqual((float(x), float(v)), tuple(map(float, env.unwrapped.state)))
                    self.assertEqual(bool(TASK_GOALS[task](x, v, done_right)), term)
                    if term:
                        break

    def test_rollout_starts(self):
        from purl.bellman_certificate.policy_gradient import rollout_task

        policy = float32_mlp(random_mlp(np.random.default_rng(0), sizes=(2, 8, 8, 3)))
        out = rollout_task(policy, 500, np.random.default_rng(4), "valley_park", max_steps=5,
                           record=True)
        S = out["record"][0][:500]
        self.assertTrue(np.all((S[:, 0] >= 0.2) & (S[:, 0] <= 0.4) & (S[:, 1] == 0.0)))
        out = rollout_task(policy, 500, np.random.default_rng(4), "right_flag", max_steps=5,
                           record=True)
        x0, _ = mc.sample_initial_states(500, np.random.default_rng(4))
        np.testing.assert_array_equal(out["record"][0][:500, 0], x0)  # unchanged draws


class TestCertificateTheory(unittest.TestCase):
    """The residual correction B - eta/(1-gamma) lower-bounds V^pi on a small finite MDP."""

    def test_residual_correction_on_random_mdp(self):
        rng = np.random.default_rng(5)
        n, gamma = 30, 0.99
        for _ in range(20):
            succ = rng.integers(0, n + 1, size=(n, 3))  # n = terminal
            pi = rng.dirichlet(np.ones(3), size=n)
            # exact V^pi
            P = np.zeros((n, n))
            for s in range(n):
                for a in range(3):
                    if succ[s, a] < n:
                        P[s, succ[s, a]] += pi[s, a]
            V = np.linalg.solve(np.eye(n) - gamma * P, -np.ones(n))
            B = V + rng.normal(0, 2, n)  # arbitrary candidate
            cont = np.where(succ < n, B[np.minimum(succ, n - 1)], 0.0)
            m = (pi * (-1 + gamma * cont)).sum(1) - B
            eta = max(0.0, -m.min())
            self.assertTrue(np.all(V >= B - eta / (1 - gamma) - 1e-9))


def synthetic_transitions(rng, n, seed_actions=None):
    """True MountainCar transitions observed in float32 (as the Gymnasium environment does)."""
    from purl.bellman_certificate.learned_dynamics import TransitionData

    s = rng.uniform(mc.STATE_LOW, mc.STATE_HIGH, size=(n, 2))
    a = rng.integers(0, 3, n)
    x2, v2, _ = mc.step(s[:, 0], s[:, 1], a)
    f32 = lambda z: z.astype(np.float32).astype(np.float64)  # noqa: E731
    starts = np.stack([rng.uniform(-0.6, -0.4, 4000), np.zeros(4000)], 1)
    return TransitionData(f32(s), a, f32(np.stack([x2, v2], 1)), np.zeros(n, bool), f32(starts))


class TestCertTasks(unittest.TestCase):
    """Task-generic goal sets, starts and learned dynamics (cert_task, learned_dynamics)."""

    @classmethod
    def setUpClass(cls):
        from purl.bellman_certificate import learned_dynamics as ld

        rng = np.random.default_rng(11)
        data = synthetic_transitions(rng, 300_000)
        x, a, y = ld.increment_samples(data)
        cls.dyn = ld.LipschitzIncrements.fit(x, a, y, lipschitz=0.01, n_cells=2 ** 13)
        cls.start = ld.start_model(data)
        cls.data = data

    def setUp(self):
        self.rng = np.random.default_rng(12)

    def test_generic_goal_reproduces_mountaincar_v0(self):
        from purl.bellman_certificate.cert_task import (
            DEFAULT_TASK,
            CertTask,
            GoalBox,
        )

        box = CertTask("v0_box", GoalBox(mc.GOAL_POS, mc.MAX_POS, mc.GOAL_VEL, mc.MAX_SPEED))
        lo, hi = random_boxes(self.rng, 5000, max_w=(0.1, 0.02))
        lo[::3, 0] = 0.5  # boxes on the goal edges
        hi[::3, 0] = np.maximum(hi[::3, 0], 0.5)
        lo[::4, 1] = 0.0
        hi[::4, 1] = np.maximum(hi[::4, 1], 0.0)
        hi[1::5, 0] = 0.5
        lo[1::5, 0] = np.minimum(lo[1::5, 0], 0.5)
        assert np.all(lo <= hi)
        args = (lo[:, 0], hi[:, 0], lo[:, 1], hi[:, 1])
        ref, gen = DEFAULT_TASK.nonterminal_part(*args), box.nonterminal_part(*args)
        np.testing.assert_array_equal(ref[4], gen[4])  # empty boxes (their coordinates are unused)
        for a_, b_ in zip(ref[:4], gen[:4]):
            np.testing.assert_array_equal(a_[~ref[4]], b_[~ref[4]])
        for a in range(3):
            s1 = DEFAULT_TASK.successor_bounds(*args, a)
            s2 = box.successor_bounds(*args, a)
            np.testing.assert_array_equal(s1.term_possible, s2.term_possible)
            np.testing.assert_array_equal(s1.term_certain, s2.term_certain)
        grid = verify.uniform_boxes(150, 150)
        np.testing.assert_array_equal(grid, verify.uniform_boxes(150, 150, box))

    def _tasks(self):
        from purl.bellman_certificate.cert_task import continual_task

        for name in ("right_flag", "left_hill", "valley_park"):
            yield name, "exact", continual_task(name)
            yield name, "learned", continual_task(name, self.dyn, self.start)

    def test_successor_enclosure_for_every_task(self):
        lo, hi = random_boxes(self.rng, 2000, max_w=(0.05, 0.01))
        lo[:50] = [-1.2, -0.07]  # wall resets
        hi[:50] = [-1.15, -0.04]
        lo[50:100] = [-0.66, -0.002]  # valley-park goal edges
        hi[50:100] = [-0.6, 0.002]
        for name, kind, task in self._tasks():
            for a in range(3):
                sb = task.successor_bounds(lo[:, 0], hi[:, 0], lo[:, 1], hi[:, 1], a)
                for p in sample_in(self.rng, lo, hi, 20):
                    x2, v2, _ = mc.step(p[:, 0], p[:, 1], a)  # the true system
                    term = task.is_terminal(x2, v2)
                    reset = (x2 == mc.MIN_POS) & (v2 == 0) & sb.reset_possible
                    in_box = ((x2 >= sb.x2[0]) & (x2 <= sb.x2[1]) & (v2 >= sb.v2[0])
                              & (v2 <= sb.v2[1]) & sb.box_valid)
                    self.assertTrue(np.all(in_box | reset), (name, kind))
                    self.assertTrue(np.all(~term | sb.term_possible | (reset & sb.reset_terminal)))
                    self.assertTrue(np.all(term | ~sb.term_certain | reset))
                    # a continuing successor lies in the nonterminal part of the successor box
                    nxl, nxh, nvl, nvh, empty = task.nonterminal_part(*sb.x2, *sb.v2)
                    cont = in_box & ~term
                    inside = (x2 >= nxl) & (x2 <= nxh) & (v2 >= nvl) & (v2 <= nvh) & ~empty
                    self.assertTrue(np.all(inside | ~cont), (name, kind))

    def test_partition_covers_nonterminal_states(self):
        for name, _, task in self._tasks():
            boxes = verify.uniform_boxes(97, 89, task)
            p = self.rng.uniform(mc.STATE_LOW, mc.STATE_HIGH, size=(20000, 2))
            p = p[~task.is_terminal(p[:, 0], p[:, 1])]
            tree = verify.Tree(boxes, (97, 89))
            tree.index_leaves(np.arange(boxes.shape[0]))
            qi, _ = tree.query(np.stack([p[:, 0], p[:, 0], p[:, 1], p[:, 1]], 1))
            self.assertEqual(np.unique(qi).size, p.shape[0], name)
            g = task.goal  # no region lies inside the goal
            self.assertFalse(np.any(g.contains_box(*boxes.T)), name)

    def test_left_hill_reset_is_terminal_in_graph(self):
        from purl.bellman_certificate.cert_task import continual_task

        task = continual_task("left_hill")
        self.assertTrue(task.reset_terminal)
        rng = np.random.default_rng(6)
        cert = random_mlp(rng, sizes=(2, 16, 16, 1))
        policy = float32_mlp(random_mlp(rng, sizes=(2, 16, 16, 3), scale=3.0))
        ver = verify.Verifier(cert, policy, task=task)
        b = verify.uniform_boxes(40, 40, task)
        st = verify.evaluate(ver, b)
        st.tree = verify.Tree(b, (40, 40))
        st.node = np.arange(b.shape[0])
        g = correction.build_graph(st, task)
        self.assertEqual(g["reset_leaves"].size, 0)
        self.assertFalse(g["reset"].any())
        c, _ = correction.solve_correction(st, g, max_iter=50)
        res = correction.corrected_initial_bound(cert, st, c, task=task)
        self.assertGreaterEqual(res["expected"], verify.TRIVIAL_BOUND - 1e-12)  # directed rounding

    def test_learned_enclosure_contains_truth(self):
        from purl.bellman_certificate import learned_dynamics as ld

        for w in (0.0, 1e-5, 1e-3, 0.05):
            xl = self.rng.uniform(mc.MIN_POS, mc.MAX_POS - w, 3000)
            xh = xl + w
            xl[:5], xh[:5] = mc.MIN_POS, mc.MIN_POS + w
            for a in range(3):
                il, ih = self.dyn.bounds(xl, xh, a)
                for u in np.linspace(0, 1, 7):
                    g = ld.true_increment(xl + u * (xh - xl), a)
                    self.assertTrue(np.all((il <= g) & (g <= ih)), (w, a))
            # cell edges map to both neighbouring cells
            e = self.dyn.edges[1:-1:97]
            il, ih = self.dyn.bounds(e, e, 1)
            self.assertTrue(np.all((il <= ld.true_increment(e, 1)) & (ld.true_increment(e, 1) <= ih)))
        self.assertTrue(all(v["all_contained"] for v in ld.check_contains_truth(self.dyn).values()))
        # pickling drops the lookup tables, which are rebuilt on use
        import pickle

        d2 = pickle.loads(pickle.dumps(self.dyn))
        np.testing.assert_array_equal(d2.bounds(xl, xh, 2)[0], self.dyn.bounds(xl, xh, 2)[0])

    def test_unobserved_action_gets_a_covering_enclosure(self):
        from purl.bellman_certificate import learned_dynamics as ld
        from purl.bellman_certificate.cert_task import continual_task

        x, a, y = ld.increment_samples(self.data)
        keep = a != 0  # action 0 never observed
        dyn = ld.LipschitzIncrements.fit(x[keep], a[keep], y[keep], lipschitz=0.01, n_cells=2 ** 10)
        self.assertEqual(dyn.meta["samples_per_action"][0], 0)
        task = continual_task("right_flag", dyn, self.start)
        lo, hi = random_boxes(self.rng, 500)
        sb = task.successor_bounds(lo[:, 0], hi[:, 0], lo[:, 1], hi[:, 1], 0)
        p = sample_in(self.rng, lo, hi, 5)
        for q in p:
            x2, v2, _ = mc.step(q[:, 0], q[:, 1], 0)
            reset = (x2 == mc.MIN_POS) & (v2 == 0) & sb.reset_possible
            self.assertTrue(np.all(((v2 >= sb.v2[0]) & (v2 <= sb.v2[1])) | reset))

    def test_corrected_certificate_sound_for_true_model_with_wide_rows(self):
        """Learned set without action-0 data: wide successor boxes use the global max of c,
        and the corrected certificate satisfies the Bellman inequality of the true model."""
        from purl.bellman_certificate import learned_dynamics as ld
        from purl.bellman_certificate.cert_task import continual_task

        x, a, y = ld.increment_samples(self.data)
        keep = a != 0
        dyn = ld.LipschitzIncrements.fit(x[keep], a[keep], y[keep], lipschitz=0.01, n_cells=2 ** 10)
        rng = np.random.default_rng(6)
        cert = random_mlp(rng, sizes=(2, 16, 16, 1))
        cert.weights[-1] = cert.weights[-1] * 10.0
        cert.biases[-1] = cert.biases[-1] - 50.0
        policy = float32_mlp(random_mlp(rng, sizes=(2, 16, 16, 3), scale=3.0))
        for name in ("right_flag", "left_hill", "valley_park"):
            task = continual_task(name, dyn, self.start)
            ver = verify.Verifier(cert, policy, task=task)
            b = verify.uniform_boxes(50, 50, task)
            st = verify.evaluate(ver, b)
            st.tree = verify.Tree(b, (50, 50))
            st.node = np.arange(b.shape[0])
            saved = correction.WIDE_CELLS
            correction.WIDE_CELLS = 4  # the 50 x 50 grid is coarse: force the wide path
            try:
                g = correction.build_graph(st, task)
            finally:
                correction.WIDE_CELLS = saved
            self.assertTrue(g["wide"][:, 0].any() and not g["wide"][:, 2].all())
            c, _ = correction.solve_correction(st, g, max_iter=300)
            st.tree.index_leaves(st.node)

            def region_c(p, agg):
                qi, leaf = st.tree.query(np.stack([p[:, 0], p[:, 0], p[:, 1], p[:, 1]], 1))
                out = np.full(p.shape[0], np.inf if agg is np.minimum else -np.inf)
                agg.at(out, qi, c[leaf])
                return out

            pts = sample_in(self.rng, st.boxes[:, [0, 2]], st.boxes[:, [1, 3]], 1)[0]
            pts = pts[~task.is_terminal(pts[:, 0], pts[:, 1])][:5000]
            probs = _softmax64(policy, pts)
            lhs = cert.forward(pts)[:, 0] - region_c(pts, np.minimum)
            rhs = np.zeros(pts.shape[0])
            for act in range(3):
                x2, v2, _ = mc.step(pts[:, 0], pts[:, 1], act)  # the true model
                done = task.is_terminal(x2, v2)
                s2 = np.stack([x2, v2], 1)
                c_n = np.where(done, 0.0, region_c(s2, np.maximum))
                bn = cert.forward(s2)[:, 0] - c_n
                rhs += probs[:, act] * (-1.0 + mc.GAMMA * np.where(done, 0.0, bn))
            self.assertTrue(np.all(lhs <= rhs + 1e-9), name)

    def test_rectangle_max_matches_brute_force(self):
        rng = np.random.default_rng(21)
        nx, nv = 37, 53
        cellv = rng.normal(size=(nx, nv))
        cellv[rng.uniform(size=(nx, nv)) < 0.1] = -np.inf
        order = rng.permutation(nx * nv)
        c = cellv.ravel()[order]  # one region per cell, shuffled
        cell = np.arange(nx * nv)[order]
        o = np.argsort(cell, kind="stable")
        graph = dict(grid=(nx, nv), cell_order=o,
                     cell_ptr=np.searchsorted(cell[o], np.arange(nx * nv + 1)))
        table = correction._rect_tables(graph, c)
        i0 = rng.integers(0, nx, 500)
        i1 = np.minimum(i0 + rng.integers(0, 12, 500), nx - 1)
        j0 = rng.integers(0, nv, 500)
        j1 = np.minimum(j0 + rng.integers(0, 40, 500), nv - 1)
        got = correction._rect_max(table, i0, i1, j0, j1)
        want = [cellv[a:b + 1, c_:d + 1].max() for a, b, c_, d in zip(i0, i1, j0, j1)]
        np.testing.assert_array_equal(got, want)

    def test_contradicting_data_is_rejected(self):
        from purl.bellman_certificate import learned_dynamics as ld

        x, a, y = ld.increment_samples(self.data)
        with self.assertRaises(ValueError):
            ld.LipschitzIncrements.fit(x, a, y, lipschitz=1e-5, n_cells=2 ** 10)

    def test_empirical_start_bound_is_below_the_true_expectation(self):
        from purl.bellman_certificate.cert_task import EmpiricalStart

        rng = np.random.default_rng(13)
        edges = np.linspace(mc.MIN_POS, mc.MAX_POS, 1801)
        for trial in range(20):
            vals = np.maximum(rng.normal(-60, 15, edges.size - 1), verify.TRIVIAL_BOUND)
            x0 = rng.uniform(-0.6, -0.4, 3000).astype(np.float32).astype(np.float64)
            st = EmpiricalStart(np.sort(x0), 0, n_bins=1800)
            res = st.expectation_lower(edges, vals)
            # exact expectation under the true start distribution U[-0.6, -0.4]
            w = np.clip(np.minimum(edges[1:], -0.4) - np.maximum(edges[:-1], -0.6), 0, None) / 0.2
            self.assertLessEqual(res["expected"], float(np.sum(w * vals)) + 1e-9)
            self.assertLessEqual(res["expected"], res["expected_empirical_cdf"])
        const = EmpiricalStart(np.sort(x0), 0).expectation_lower(edges, np.full(1800, -50.0))
        self.assertAlmostEqual(const["expected"], -50.0 - const["p_v_nonzero"] * 50.0, places=6)


if __name__ == "__main__":
    unittest.main()
