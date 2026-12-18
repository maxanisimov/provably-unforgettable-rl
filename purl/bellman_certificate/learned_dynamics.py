"""Confidence sets for the MountainCar dynamics and start distribution, learned from samples.

Structural assumption (known to the learner; the physics constants are not):

    v1 = v + g_a(x),   v' = clip(v1, -0.07, 0.07),   x' = clip(x + v', -1.2, 0.6),
    v' = 0 if x' = -1.2 and v' < 0 (wall reset),

with an unknown velocity increment g_a that is L-Lipschitz in x for each action a. The true
float64 simulator is this model up to FLOAT_STEP_ERR (``mountain_car.py``), which the bounds
already account for.

The learner observes float32 states (Gymnasium casts the float64 state). A transition with
an unclipped velocity (|v'| < 0.07) and no wall reset reveals

    y = v'_obs - v_obs = g_a(x) + e,   |e| <= EPS_Y,   |x - x_obs| <= EPS_X,

so for every interval I = [xl, xh] (``LipschitzIncrements``)

    g_a(I) subset [max_n (y_n - EPS_Y - L (d_n(I) + EPS_X)), min_n (y_n + EPS_Y + L (d_n(I) + EPS_X))],
    d_n(I) = max(|xl - x_n|, |xh - x_n|).

Any subset of samples gives a valid enclosure; we use the 2K samples nearest to each cell of a
fine grid. An action never observed gets [-2 v_max, 2 v_max], which covers every successor. The enclosure holds deterministically under the assumption: if the data contradict it
(an empty enclosure), fitting fails. The start distribution is handled by
``cert_task.EmpiricalStart`` (DKW + Clopper-Pearson, holds with probability >= 1 - delta).
"""

from __future__ import annotations

import time
from dataclasses import dataclass

import numpy as np

from . import interval as iv
from . import mountain_car as mc
from .cert_task import EmpiricalStart
from .networks import MLP, policy_probs
from .rollouts import sample_actions

EPS_X = 2.0 ** -24  # |x - float32(x)| for |x| < 2
EPS_V = 2.0 ** -28  # |v - float32(v)| for |v| < 0.125
EPS_Y = 2 * EPS_V + 2e-15  # two observation roundings + float64 step and subtraction errors
CLIP_GUARD = 0.0699  # |v'_obs| above this may be clipped (float32(0.07) > 0.07)
RESET_GUARD = mc.MIN_POS + 1e-4  # x'_obs below this may be a wall reset


# ----------------------------------------------------------------------- data collection


@dataclass
class TransitionData:
    s: np.ndarray  # (N, 2) observed states (float32 values)
    a: np.ndarray  # (N,)
    s2: np.ndarray  # (N, 2) observed successors
    terminated: np.ndarray  # (N,)
    starts: np.ndarray  # (M, 2) observed initial states (every reset)

    def save(self, path):
        np.savez_compressed(path, s=self.s.astype(np.float32), a=self.a.astype(np.int8),
                            s2=self.s2.astype(np.float32), terminated=self.terminated,
                            starts=self.starts.astype(np.float32))

    @staticmethod
    def load(path) -> "TransitionData":
        d = np.load(path)
        return TransitionData(d["s"].astype(np.float64), d["a"].astype(np.int64),
                              d["s2"].astype(np.float64), d["terminated"],
                              d["starts"].astype(np.float64))


def collect_transitions(make_env, policy: MLP, n: int, seed: int, n_envs: int = 64,
                        verbose: bool = False) -> TransitionData:
    """n transitions from `n_envs` copies of the (black-box) environment, acting with the
    stochastic policy on the float32 observations. Every reset contributes a start sample."""
    t0 = time.time()
    envs = [make_env() for _ in range(n_envs)]
    ss = np.random.SeedSequence(seed)
    env_seed, act_seed = ss.spawn(2)
    rng = np.random.default_rng(act_seed)  # never shares a stream with the environments
    env_seeds = env_seed.generate_state(n_envs)
    obs = np.stack([e.reset(seed=int(s))[0][:2] for e, s in zip(envs, env_seeds)])
    starts = [obs.copy()]
    S, A, S2, T = [], [], [], []
    count = 0
    while count < n:
        m = min(n_envs, n - count)
        o = obs[:m].copy()  # obs is updated in place below
        a = sample_actions(policy_probs(policy, o), rng)
        nxt = np.empty_like(o)
        term = np.zeros(m, bool)
        for i in range(m):
            o2, _, te, tr, _ = envs[i].step(int(a[i]))
            nxt[i] = o2[:2]
            term[i] = te
            if te or tr:
                obs[i] = envs[i].reset()[0][:2]
                starts.append(obs[i:i + 1].copy())
            else:
                obs[i] = o2[:2]
        S.append(o.astype(np.float64))
        A.append(a)
        S2.append(nxt.astype(np.float64))
        T.append(term)
        count += m
        if verbose and (count // m) % 2000 == 0:
            print(f"  collected {count:,} transitions ({time.time() - t0:.0f}s)", flush=True)
    return TransitionData(np.concatenate(S), np.concatenate(A), np.concatenate(S2),
                          np.concatenate(T), np.concatenate(starts).astype(np.float64))


# ------------------------------------------------------------------- dynamics enclosure


def increment_samples(data: TransitionData):
    """(x, a, y) for the transitions that reveal g_a(x): no velocity clip, no wall reset."""
    keep = (np.abs(data.s2[:, 1]) < CLIP_GUARD) & (data.s2[:, 0] > RESET_GUARD)
    keep &= np.abs(data.s[:, 1]) <= mc.MAX_SPEED  # sanity
    return data.s[keep, 0], data.a[keep], data.s2[keep, 1] - data.s[keep, 1]


def _sparse_table(arr: np.ndarray, op):
    levels = [arr]
    k = 1
    while 2 * k <= arr.size:
        prev = levels[-1]
        nxt = prev.copy()
        nxt[: arr.size - k] = op(prev[: arr.size - k], prev[k:])
        levels.append(nxt)
        k *= 2
    return np.stack(levels)


class LipschitzIncrements:
    """Sound enclosure of g_a over intervals, from per-cell enclosures on a fine grid.

    For a query [xl, xh] the cells covering it are found with ``searchsorted`` on the cell
    edges (the very edges the cell enclosures were computed for) and their enclosures are
    combined by a range min/max (sparse tables, rebuilt lazily after unpickling).
    """

    def __init__(self, edges, lo, hi, lipschitz: float, meta: dict | None = None):
        self.edges = np.asarray(edges, dtype=np.float64)
        self.lo = np.asarray(lo, dtype=np.float64)  # (A, n_cells)
        self.hi = np.asarray(hi, dtype=np.float64)
        self.lipschitz = float(lipschitz)
        self.meta = dict(meta or {})
        self.mid = 0.5 * (self.lo + self.hi)
        self._tables = None

    # -- persistence / pickling (worker processes rebuild the tables)
    def __getstate__(self):
        d = dict(self.__dict__)
        d["_tables"] = None
        return d

    def save(self, path):
        np.savez_compressed(path, edges=self.edges, lo=self.lo, hi=self.hi,
                            lipschitz=self.lipschitz)

    @staticmethod
    def load(path) -> "LipschitzIncrements":
        d = np.load(path)
        return LipschitzIncrements(d["edges"], d["lo"], d["hi"], float(d["lipschitz"]))

    @property
    def n_cells(self) -> int:
        return self.lo.shape[1]

    def _cells(self, xl, xh):
        n = self.n_cells
        i0 = np.clip(np.searchsorted(self.edges, xl, side="right") - 1, 0, n - 1)
        i1 = np.clip(np.searchsorted(self.edges, xh, side="left") - 1, 0, n - 1)
        return i0, np.maximum(i1, i0)

    def bounds(self, xl, xh, action: int):
        """Enclosure [il, ih] of g_action(x) for x in [xl, xh] (arrays)."""
        if self._tables is None:
            self._tables = [(_sparse_table(self.lo[a], np.minimum),
                             _sparse_table(self.hi[a], np.maximum))
                            for a in range(self.lo.shape[0])]
        xl = np.asarray(xl, dtype=np.float64)
        xh = np.asarray(xh, dtype=np.float64)
        assert np.all(xl >= self.edges[0]) and np.all(xh <= self.edges[-1]), "outside the grid"
        i0, i1 = self._cells(xl, xh)
        length = i1 - i0 + 1
        j = np.floor(np.log2(length)).astype(np.int64)
        j = np.where((1 << (j + 1)) <= length, j + 1, j)  # guard against log2 rounding
        j = np.where((1 << j) > length, j - 1, j)
        tlo, thi = self._tables[action]
        i2 = i1 - (1 << j) + 1
        il = np.minimum(tlo[j, i0], tlo[j, i2])
        ih = np.maximum(thi[j, i0], thi[j, i2])
        return il, ih

    def derivative_bounds(self, xl, xh, action: int):
        """Clarke derivative of an L-Lipschitz g_a: [-L, L]."""
        n = np.shape(xl)
        return np.full(n, -self.lipschitz), np.full(n, self.lipschitz)

    def nominal(self, x, action):
        """Point model for training: the midpoint of the enclosure of the cell containing x."""
        idx = np.clip(np.searchsorted(self.edges, np.asarray(x), side="right") - 1, 0,
                      self.n_cells - 1)
        return self.mid[action, idx]

    @staticmethod
    def fit(x, a, y, lipschitz: float, n_actions: int = mc.N_ACTIONS, n_cells: int = 2 ** 15,
            k_nearest: int = 8, eps_y: float = EPS_Y, eps_x: float = EPS_X):
        edges = np.linspace(mc.MIN_POS, mc.MAX_POS, n_cells + 1)
        el, eh = edges[:-1], edges[1:]
        centre = 0.5 * (el + eh)
        lo = np.empty((n_actions, n_cells))
        hi = np.empty((n_actions, n_cells))
        counts = np.zeros(n_actions, np.int64)
        for act in range(n_actions):
            sel = a == act
            xs, ys = x[sel], y[sel]
            order = np.argsort(xs, kind="stable")
            xs, ys = xs[order], ys[order]
            counts[act] = xs.size
            if xs.size == 0:
                # No information: any increment in [-2 v_max, 2 v_max] already reaches every
                # clipped successor velocity from every v, so this enclosure is sound.
                lo[act] = iv.down(-2.0 * mc.MAX_SPEED)
                hi[act] = iv.up(2.0 * mc.MAX_SPEED)
                continue
            j = np.searchsorted(xs, centre)
            cand = np.clip(j[:, None] + np.arange(-k_nearest, k_nearest)[None, :], 0, xs.size - 1)
            xn, yn = xs[cand], ys[cand]
            # |a - b| <= next float above |fl(a - b)|
            d = iv.up(np.maximum(np.abs(el[:, None] - xn), np.abs(eh[:, None] - xn)))
            r = iv.up(eps_y + iv.up(lipschitz * iv.up(d + eps_x)))
            lo[act] = iv.down(yn - r).max(axis=1)
            hi[act] = iv.up(yn + r).min(axis=1)
            bad = lo[act] > hi[act]
            if np.any(bad):
                k = int(np.flatnonzero(bad)[0])
                raise ValueError(
                    f"data contradict the Lipschitz assumption (L={lipschitz}) for action {act} "
                    f"near x={centre[k]:.4f}: enclosure [{lo[act, k]:.3g}, {hi[act, k]:.3g}]")
        meta = dict(n_cells=n_cells, k_nearest=k_nearest, eps_y=eps_y, eps_x=eps_x,
                    samples_per_action=counts.tolist())
        return LipschitzIncrements(edges, lo, hi, lipschitz, meta)

    def summary(self) -> dict:
        w = self.hi - self.lo
        return dict(lipschitz=self.lipschitz, **self.meta,
                    width_median=np.median(w, axis=1).tolist(),
                    width_p99=np.quantile(w, 0.99, axis=1).tolist(),
                    width_max=w.max(axis=1).tolist())


def start_model(data: TransitionData, delta_x: float = 0.005, delta_v: float = 0.005,
                **kw) -> EmpiricalStart:
    x0 = np.sort(data.starts[:, 0])
    return EmpiricalStart(x0, int(np.sum(data.starts[:, 1] != 0.0)), delta_x, delta_v, **kw)


def true_increment(x, action):
    """The true MountainCar increment (for post-hoc checks only)."""
    return (action - 1) * mc.FORCE + np.cos(3 * np.asarray(x)) * (-mc.GRAVITY)


def check_contains_truth(model: LipschitzIncrements, n_per_cell: int = 4) -> dict:
    """Post-hoc check with the true MDP: does every cell enclosure contain the true g_a?"""
    out = {}
    u = (np.arange(n_per_cell) + 0.5) / n_per_cell
    x = (model.edges[:-1, None] + u[None, :] * np.diff(model.edges)[:, None])
    x = np.concatenate([x, model.edges[:-1, None], model.edges[1:, None]], axis=1)
    for a in range(model.lo.shape[0]):
        g = true_increment(x, a)
        ok = (g >= model.lo[a][:, None]) & (g <= model.hi[a][:, None])
        out[a] = dict(all_contained=bool(ok.all()), frac_cells_ok=float(ok.all(axis=1).mean()),
                      max_violation=float(np.max(np.maximum(model.lo[a][:, None] - g,
                                                            g - model.hi[a][:, None]))))
    return out
