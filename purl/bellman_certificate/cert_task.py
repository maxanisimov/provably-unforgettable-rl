"""Certification tasks: goal set, start distribution and (true or learned) dynamics.

Every bound in ``bellman``, ``verify`` and ``correction`` takes a ``CertTask``. The default,
``DEFAULT_TASK``, is MountainCar-v0 exactly as in the rest of the project (goal
{x >= 0.5, v >= 0}, x0 ~ U[-0.6, -0.4], v0 = 0, the true physics) and runs the original code
paths, so all earlier results reproduce bit for bit.

Other tasks have

* a closed **goal box** ``GoalBox`` (the episode terminates when the successor lies in it);
  ``continual_task`` builds those of the continuous MountainCar sequence
  (``purl/discrete_state_envs/mountain_car/continuous_tasks.py``);
* a **start model**: ``UniformStart`` (known x0 ~ U[lo, hi], v0 = 0) or ``EmpiricalStart``
  (learned from observed starts: DKW band on the x0 CDF and a Clopper-Pearson bound on
  P(v0 != 0); see ``learned_dynamics``);
* **dynamics**: ``None`` (the true physics) or an object enclosing the unknown velocity
  increment g_a(x) of the structural model v' = clip(v + g_a(x)), x' = clip(x + v')
  (``learned_dynamics.LipschitzIncrements``).
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np

from . import interval as iv
from . import mountain_car as mc

TRIVIAL_BOUND = float(iv.down(-1.0 / (1.0 - mc.GAMMA)))  # V >= -1/(1-gamma) ~ -100


@dataclass(frozen=True)
class GoalBox:
    """Closed goal set [xl, xh] x [vl, vh] (clipped to the state box)."""

    xl: float
    xh: float
    vl: float
    vh: float

    def contains_point(self, x, v):
        x, v = np.asarray(x), np.asarray(v)
        return (x >= self.xl) & (x <= self.xh) & (v >= self.vl) & (v <= self.vh)

    def intersects(self, xl, xh, vl, vh):
        return (xh >= self.xl) & (xl <= self.xh) & (vh >= self.vl) & (vl <= self.vh)

    def contains_box(self, xl, xh, vl, vh):
        return (xl >= self.xl) & (xh <= self.xh) & (vl >= self.vl) & (vh <= self.vh)

    def nonterminal_part(self, xl, xh, vl, vh):
        """Closed box enclosing (box minus goal), and a mask of boxes inside the goal.

        A box whose v-range lies in the goal's keeps only the x outside [gxl, gxh] (if that is
        one side); symmetrically in v. Other boxes are returned unchanged (superset).
        """
        xl, xh, vl, vh = (np.asarray(t, dtype=np.float64) for t in (xl, xh, vl, vh))
        inx = (xl >= self.xl) & (xh <= self.xh)
        inv = (vl >= self.vl) & (vh <= self.vh)
        empty = inx & inv
        xl2 = np.where(inv & (xl >= self.xl) & (xh > self.xh), np.maximum(xl, self.xh), xl)
        xh2 = np.where(inv & (xl < self.xl) & (xh <= self.xh), np.minimum(xh, self.xl), xh)
        vl2 = np.where(inx & (vl >= self.vl) & (vh > self.vh), np.maximum(vl, self.vh), vl)
        vh2 = np.where(inx & (vl < self.vl) & (vh <= self.vh), np.minimum(vh, self.vl), vh)
        return xl2, xh2, vl2, vh2, empty

    def restrict(self, boxes: np.ndarray, return_index: bool = False):
        """Split boxes at the goal's interior velocity edges where they overlap the goal in x,
        then clip to the complement of the goal (closed superset) and drop empty boxes."""
        src = np.arange(boxes.shape[0])
        for e in (self.vl, self.vh):
            if not (-mc.MAX_SPEED < e < mc.MAX_SPEED):
                continue
            xl, xh, vl, vh = boxes.T
            straddle = (vl < e) & (vh > e) & (xh > self.xl) & (xl < self.xh)
            if np.any(straddle):
                s = boxes[straddle]
                lower = s.copy()
                lower[:, 3] = e
                upper = s.copy()
                upper[:, 2] = e
                boxes = np.concatenate([boxes[~straddle], lower, upper])
                src = np.concatenate([src[~straddle], src[straddle], src[straddle]])
        xl, xh, vl, vh, empty = self.nonterminal_part(*boxes.T)
        out = np.stack([xl, xh, vl, vh], axis=1)[~empty]
        return (out, src[~empty]) if return_index else out


# ------------------------------------------------------------------------ start models


def _uniform_expectation_lower(edges, vals, width):
    """Sound lower bound on sum_k p_k vals_k, p_k = (edge_{k+1} - edge_k) / width."""
    p_lo = iv.down(iv.down(edges[1:] - edges[:-1]) / width)
    base = float(vals.min())
    s = 0.0
    for p, val in zip(p_lo, vals):  # sequential sum with downward rounding
        s = float(iv.down(s + iv.down(p * iv.down(val - base))))
    return float(iv.down(base + s)), base


@dataclass(frozen=True)
class UniformStart:
    """Known start distribution x0 ~ U[lo, hi], v0 = 0."""

    lo: float
    hi: float
    n_bins: int = 4096

    def bin_edges(self, n_bins: int | None = None):
        return np.linspace(self.lo, self.hi, (n_bins or self.n_bins) + 1)

    def sample(self, n: int, rng: np.random.Generator):
        return rng.uniform(self.lo, self.hi, size=n), np.zeros(n)

    def expectation_lower(self, edges, vals) -> dict:
        """vals[k] <= V on the closed segment [edges[k], edges[k+1]] x {0}."""
        expected, worst = _uniform_expectation_lower(edges, vals, iv.up(self.hi - self.lo))
        return dict(expected=expected, worst=worst)


@dataclass(frozen=True, eq=False)
class EmpiricalStart:
    """Start distribution known only through n observed starts (float32 observations).

    With probability >= 1 - delta_x - delta_v (Massart's DKW inequality and a one-sided
    Clopper-Pearson bound), for the true start distribution mu

        E_mu[V(s0)] >= E_lower - p_v * (max_k g_k + 1/(1-gamma)),

    where E_lower minimises sum_k g_k mu_x(bin_k) over every x0 CDF within eps of the
    empirical one (box relaxation of the band, solved in closed form by summation by parts),
    g_k <= V on bin_k x {0} widened by the observation error, and p_v >= P(v0 != 0).
    """

    x0: np.ndarray  # observed start positions, sorted
    n_v_nonzero: int  # observed starts with v0 != 0
    delta_x: float = 0.005
    delta_v: float = 0.005
    x_obs_err: float = 2.0 ** -24  # |x - float32(x)| for |x| < 2
    n_bins: int = 8192
    support: tuple = (mc.MIN_POS, mc.MAX_POS)

    @property
    def n(self) -> int:
        return int(self.x0.size)

    def eps_dkw(self) -> float:
        return float(iv.up(math.sqrt(math.log(2.0 / self.delta_x) / (2.0 * self.n)))) + 1e-15

    def p_v_nonzero(self) -> float:
        k, n = self.n_v_nonzero, self.n
        if k >= n:
            return 1.0
        if k == 0:  # exact: 1 - delta^(1/n)
            return min(1.0, float(-math.expm1(math.log(self.delta_v) / n)) + 1e-12)
        from scipy.stats import beta

        return min(1.0, float(beta.ppf(1.0 - self.delta_v, k + 1, n - k)) + 1e-12)

    def bin_edges(self, n_bins: int | None = None):
        return np.linspace(*self.support, (n_bins or self.n_bins) + 1)

    def sample(self, n: int, rng: np.random.Generator):
        """Resample observed starts (training only)."""
        return rng.choice(self.x0, size=n), np.zeros(n)

    def expectation_lower(self, edges, vals) -> dict:
        vals = np.asarray(vals, dtype=np.float64)
        assert np.all(np.diff(edges) > 2 * self.x_obs_err)
        # true x0 is within x_obs_err of the observed one: neighbouring bins
        g = vals.copy()
        g[1:] = np.minimum(g[1:], vals[:-1])
        g[:-1] = np.minimum(g[:-1], vals[1:])
        eps = self.eps_dkw()
        F = np.searchsorted(self.x0, edges[1:-1], side="right") / self.n  # empirical CDF
        f_hi = np.minimum(1.0, iv.up(F + eps))
        f_lo = np.maximum(0.0, iv.down(F - eps))
        d_lo = iv.down(g[1:] - g[:-1])
        d_hi = iv.up(g[1:] - g[:-1])
        # max over F in [f_lo, f_hi] of F * d, rounded up (d enclosed by [d_lo, d_hi])
        term = np.maximum.reduce([iv.up(f_hi * d_hi), iv.up(f_lo * d_hi),
                                  iv.up(f_hi * d_lo), iv.up(f_lo * d_lo)])
        total = float(iv.up(iv.up(math.fsum(term)) + 1e-12 * float(np.abs(term).sum())))
        e_lower = float(iv.down(g[-1] - total))
        p_v = self.p_v_nonzero()
        loss = float(iv.up(p_v * iv.up(float(g.max()) - TRIVIAL_BOUND)))
        expected = float(iv.down(e_lower - loss))
        return dict(expected=max(expected, TRIVIAL_BOUND), worst=float(g.min()), dkw_eps=eps,
                    p_v_nonzero=p_v, expected_empirical_cdf=float(
                        np.sum(g * np.diff(np.concatenate([[0.0], F, [1.0]])))))


# ------------------------------------------------------------------------------- tasks


def _legacy_restrict(boxes: np.ndarray, return_index: bool = False):
    """MountainCar-v0: split boxes that straddle v = 0 to the right of the goal, then clip to
    the nonterminal set {not (x >= 0.5 and v >= 0)} (closed superset) and drop empty boxes."""
    src = np.arange(boxes.shape[0])
    xl, xh, vl, vh = boxes.T
    straddle = (vl < 0) & (vh > 0) & (xh > mc.GOAL_POS)
    if np.any(straddle):
        s = boxes[straddle]
        lower = s.copy()
        lower[:, 3] = 0.0
        upper = s.copy()
        upper[:, 2] = 0.0
        boxes = np.concatenate([boxes[~straddle], lower, upper])
        src = np.concatenate([src[~straddle], src[straddle], src[straddle]])
    xl, xh, vl, vh, empty = mc.nonterminal_part(*boxes.T)
    out = np.stack([xl, xh, vl, vh], axis=1)[~empty]
    return (out, src[~empty]) if return_index else out


@dataclass(eq=False)
class CertTask:
    name: str
    goal: GoalBox | None = None  # None: MountainCar-v0 (original code path)
    start: object = field(default_factory=lambda: UniformStart(mc.INIT_POS_LOW,
                                                               mc.INIT_POS_HIGH))
    dynamics: object | None = None  # None: the true MountainCar physics
    float_step_err: float = mc.FLOAT_STEP_ERR

    @property
    def reset_terminal(self) -> bool:
        return self.goal is not None and bool(self.goal.contains_point(mc.MIN_POS, 0.0))

    @property
    def legacy(self) -> bool:
        return self.goal is None and self.dynamics is None

    def successor_bounds(self, xl, xh, vl, vh, action: int) -> mc.SuccessorBounds:
        if self.goal is None and self.dynamics is None:
            return mc.successor_bounds(xl, xh, vl, vh, action)
        return mc.successor_bounds(xl, xh, vl, vh, action, increment=self.dynamics,
                                   goal=self.goal, reset_terminal=self.reset_terminal)

    @staticmethod
    def jacobian_bounds(sb: mc.SuccessorBounds):
        return mc.jacobian_bounds(sb)

    def nonterminal_part(self, xl, xh, vl, vh):
        if self.goal is None:
            return mc.nonterminal_part(xl, xh, vl, vh)
        return self.goal.nonterminal_part(xl, xh, vl, vh)

    def is_terminal(self, x, v):
        if self.goal is None:
            return mc.is_terminal(x, v)
        return self.goal.contains_point(x, v)

    def is_terminal_segment(self, xl, xh):
        """Whether the start segment [xl, xh] x {0} meets the goal."""
        if self.goal is None:
            return np.asarray(xh) >= mc.GOAL_POS
        return self.goal.intersects(np.asarray(xl), np.asarray(xh), 0.0, 0.0)

    def restrict_nonterminal(self, boxes: np.ndarray, return_index: bool = False):
        if self.goal is None:
            return _legacy_restrict(boxes, return_index)
        return self.goal.restrict(boxes, return_index)

    def step(self, x, v, a):
        """Point successor (x', v', terminated): the true physics, or the nominal learned model
        (used for training the certificate only, never for bounds)."""
        if self.dynamics is None:
            x2, v2, done = mc.step(x, v, a)
            return (x2, v2, done) if self.goal is None else (x2, v2, self.is_terminal(x2, v2))
        x = np.asarray(x, dtype=np.float64)
        v = np.asarray(v, dtype=np.float64)
        v = np.clip(v + self.dynamics.nominal(x, a), -mc.MAX_SPEED, mc.MAX_SPEED)
        x = np.clip(x + v, mc.MIN_POS, mc.MAX_POS)
        v = np.where((x == mc.MIN_POS) & (v < 0), 0.0, v)
        return x, v, self.is_terminal(x, v)


DEFAULT_TASK = CertTask("mountaincar_v0")


def goal_box(name: str) -> GoalBox:
    """Goal of a task of the continuous MountainCar sequence, as a box in the state space:
    goal_low <= x <= goal_high and |v| <= goal_speed_max (``continuous_tasks.task_goal``)."""
    from purl.discrete_state_envs.mountain_car.continuous_tasks import TASKS

    t = TASKS[name]
    vmax = min(float(t.goal_speed_max), mc.MAX_SPEED)
    return GoalBox(max(float(t.goal_low), mc.MIN_POS), min(float(t.goal_high), mc.MAX_POS),
                   -vmax, vmax)


def continual_task(name: str, dynamics=None, start=None) -> CertTask:
    """A task of the continuous sequence (right_flag, left_hill, valley_park). Defaults: the
    true physics and the known uniform start range."""
    from purl.discrete_state_envs.mountain_car.continuous_tasks import TASKS

    if start is None:
        start = UniformStart(*map(float, TASKS[name].start_position_range))
    return CertTask(name, goal_box(name), start, dynamics)
