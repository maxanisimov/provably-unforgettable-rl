"""ReLU MLPs as plain float64 numpy arrays, with sound interval bound propagation (IBP).

An ``MLP`` computes  y = W_L relu(... relu(W_1 z + b_1) ...) + b_L  on the input features
z = s_hat = (s - in_center) / in_scale, optionally extended (``energy=True``, certificate only)
by the normalised mechanical energy  H_hat = (H - H_CENTER) / H_SCALE,
H(x, v) = v^2 / 2 + (g / 3) sin(3x), whose level sets approximate the separatrices of
MountainCar. Weights are float64 values, so the network is a well-defined real function.

Bounds are sound for exact real arithmetic. For the policy we optionally also cover the
float32 forward pass that Stable-Baselines3 executes (``float32=True``): the observation
cast to float32 is handled exactly, and every affine layer is widened by Higham's
rounding-error bound for binary32.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from . import interval as iv

CHUNK = 65536

GRAVITY = 0.0025  # MountainCar-v0 gravity (feature definition only)
G3 = GRAVITY / 3.0
H_CENTER = 0.00122
H_SCALE = 0.00206


def energy(x, v):
    x = np.asarray(x, dtype=np.float64)
    v = np.asarray(v, dtype=np.float64)
    return 0.5 * v * v + G3 * np.sin(3.0 * x)


def energy_interval(xl, xh, vl, vh):
    """Sound enclosure of H over a box."""
    sql = np.where(vl >= 0, vl * vl, np.where(vh <= 0, vh * vh, 0.0))
    sqh = np.maximum(vl * vl, vh * vh)
    sql, sqh = iv.down(sql), iv.up(sqh)
    tl, th = iv.scale(xl, xh, 3.0)
    sl, sh = iv.sin_interval(tl, th)
    al, ah = iv.scale(sl, sh, G3)
    return iv.add(*iv.scale(sql, sqh, 0.5), al, ah)


@dataclass
class MLP:
    weights: list  # [(n_out, n_in) float64]
    biases: list  # [(n_out,) float64]
    in_center: np.ndarray
    in_scale: np.ndarray
    meta: dict = field(default_factory=dict)
    energy: bool = False
    # Task-conditioned policies take a one-hot task ID after the state features. ``n_tasks`` is
    # its length and ``task`` the active task; the ID enters every computation, including the
    # bound propagation, as exact constant inputs.
    n_tasks: int = 0
    task: int | None = None

    def for_task(self, task: int) -> "MLP":
        assert self.n_tasks > 0 and 0 <= task < self.n_tasks
        return MLP(self.weights, self.biases, self.in_center, self.in_scale, dict(self.meta),
                   self.energy, self.n_tasks, task)

    def task_inputs(self, n: int, dtype=np.float64) -> np.ndarray:
        assert self.task is not None, "set the task with for_task(k)"
        oh = np.zeros((n, self.n_tasks), dtype=dtype)
        oh[:, self.task] = 1
        return oh

    @property
    def n_params(self) -> int:
        return int(sum(w.size + b.size for w, b in zip(self.weights, self.biases)))

    def flat_params(self) -> np.ndarray:
        return np.concatenate(
            [np.concatenate([w.ravel(), b.ravel()]) for w, b in zip(self.weights, self.biases)]
        )

    def with_flat_params(self, theta: np.ndarray) -> "MLP":
        ws, bs, k = [], [], 0
        for w, b in zip(self.weights, self.biases):
            ws.append(theta[k : k + w.size].reshape(w.shape).astype(np.float64))
            k += w.size
            bs.append(theta[k : k + b.size].astype(np.float64))
            k += b.size
        return MLP(ws, bs, self.in_center.copy(), self.in_scale.copy(), dict(self.meta),
                   self.energy, self.n_tasks, self.task)

    # --------------------------------------------------------------- point evaluation
    def forward(self, s, dtype=np.float64) -> np.ndarray:
        """Plain (non-rigorous) forward pass, used for training data and plots."""
        s = np.asarray(s, dtype=dtype)
        h = (s - self.in_center.astype(dtype)) / self.in_scale.astype(dtype)
        if self.energy:
            e = (energy(s[..., 0], s[..., 1]) - H_CENTER) / H_SCALE
            h = np.concatenate([h, e[..., None].astype(dtype)], axis=-1)
        if self.n_tasks:
            h = np.concatenate([h, self.task_inputs(h.shape[0], dtype)], axis=-1)
        n = len(self.weights)
        for k, (w, b) in enumerate(zip(self.weights, self.biases)):
            h = h @ w.astype(dtype).T + b.astype(dtype)
            if k < n - 1:
                h = np.maximum(h, 0)
        return h

    def save(self, path):
        np.savez(
            path,
            n_layers=len(self.weights),
            in_center=self.in_center,
            in_scale=self.in_scale,
            energy=self.energy,
            n_tasks=self.n_tasks,
            task=-1 if self.task is None else self.task,
            **{f"W{k}": w for k, w in enumerate(self.weights)},
            **{f"b{k}": b for k, b in enumerate(self.biases)},
        )

    @staticmethod
    def load(path) -> "MLP":
        d = np.load(path)
        n = int(d["n_layers"])
        return MLP(
            [d[f"W{k}"] for k in range(n)],
            [d[f"b{k}"] for k in range(n)],
            d["in_center"],
            d["in_scale"],
            energy=bool(d["energy"]) if "energy" in d else False,
            n_tasks=int(d["n_tasks"]) if "n_tasks" in d else 0,
            task=(None if "task" not in d or int(d["task"]) < 0 else int(d["task"])),
        )


@dataclass
class ParamBox:
    """Orthotope [theta - r_lo, theta + r_hi] over all weights and biases of an MLP."""

    wlo: list
    whi: list
    blo: list
    bhi: list

    @staticmethod
    def around(net: MLP, radius) -> "ParamBox":
        """radius: scalar (uniform L-inf) or flat array with one entry per parameter."""
        r = np.broadcast_to(np.asarray(radius, dtype=np.float64), (net.n_params,))
        lo = iv.down(net.flat_params() - r)
        hi = iv.up(net.flat_params() + r)
        nl, nh = net.with_flat_params(lo), net.with_flat_params(hi)
        return ParamBox(nl.weights, nh.weights, nl.biases, nh.biases)

    @staticmethod
    def point(net: MLP) -> "ParamBox":
        return ParamBox(net.weights, net.weights, net.biases, net.biases)

    def sample(self, rng: np.random.Generator, net: MLP) -> MLP:
        flo = np.concatenate([np.concatenate([w.ravel(), b.ravel()])
                              for w, b in zip(self.wlo, self.blo)])
        fhi = np.concatenate([np.concatenate([w.ravel(), b.ravel()])
                              for w, b in zip(self.whi, self.bhi)])
        return net.with_flat_params(rng.uniform(flo, fhi))


# ------------------------------------------------------------------ sound affine maps


def point_affine_mr(lo, hi, w, b):
    """Midpoint-radius enclosure of {W x + b : x in [lo, hi]} for point W, b.

    Exact (up to the rigorous rounding term) because W is a point matrix.
    """
    c = (lo + hi) * 0.5
    r = iv.up(np.maximum(hi - c, c - lo))
    yc = c @ w.T + b
    wa = np.abs(w)
    yr = r @ wa.T
    n = lo.shape[-1]
    err = iv.affine_error(np.abs(c) @ wa.T + np.abs(b), n + 1)
    rad = iv.up(yr * (1.0 + 2.0 * iv.gamma(n + 1)) + err)
    return iv.down(yc - rad), iv.up(yc + rad)


def normalise_interval(net: MLP, lo, hi):
    zl = iv.down((iv.down(lo - net.in_center)) / net.in_scale)
    zh = iv.up((iv.up(hi - net.in_center)) / net.in_scale)
    if net.energy:
        el, eh = energy_interval(lo[:, 0], hi[:, 0], lo[:, 1], hi[:, 1])
        el = iv.down(iv.down(el - H_CENTER) / H_SCALE)
        eh = iv.up(iv.up(eh - H_CENTER) / H_SCALE)
        zl = np.concatenate([zl, el[:, None]], axis=1)
        zh = np.concatenate([zh, eh[:, None]], axis=1)
    if net.n_tasks:  # the one-hot task ID: exact constants
        oh = net.task_inputs(zl.shape[0])
        zl = np.concatenate([zl, oh], axis=1)
        zh = np.concatenate([zh, oh], axis=1)
    return zl, zh


def _widen(lo, hi, e):
    return iv.down(lo - e), iv.up(hi + e)


def ibp_hidden(net: MLP, lo, hi, pbox: ParamBox | None = None, float32: bool = False):
    """Propagate the input box through all hidden layers.

    Returns (pre_activation_bounds, (h_lo, h_hi)) where h is the last hidden activation.
    """
    zl, zh = normalise_interval(net, lo, hi)
    if float32:
        # (o - c)/s evaluated in float32: two roundings, relative error <= 2 u32 (1 + u32).
        # The task-ID columns are passed through unchanged (exact).
        e = iv.up(np.maximum(np.abs(zl), np.abs(zh)) * (3.0 * iv.U32)) + iv.TINY
        if net.n_tasks:
            e[:, -net.n_tasks:] = 0.0
        zl, zh = _widen(zl, zh, e)
    pre = []
    n = len(net.weights)
    for k in range(n - 1):
        zl, zh = _layer(net, k, zl, zh, pbox, float32, nonneg=(k > 0))
        pre.append((zl, zh))
        zl, zh = np.maximum(zl, 0.0), np.maximum(zh, 0.0)
    return pre, (zl, zh)


def _layer(net: MLP, k: int, zl, zh, pbox, float32, nonneg):
    if pbox is None:
        w, b = net.weights[k], net.biases[k]
        ol, oh = point_affine_mr(zl, zh, w, b)
        wabs, babs = np.abs(w), np.abs(b)
    else:
        ol, oh = iv.interval_affine(zl, zh, pbox.wlo[k], pbox.whi[k], pbox.blo[k],
                                    pbox.bhi[k], nonneg_input=nonneg)
        wabs = np.maximum(np.abs(pbox.wlo[k]), np.abs(pbox.whi[k]))
        babs = np.maximum(np.abs(pbox.blo[k]), np.abs(pbox.bhi[k]))
    if float32:
        ol, oh = _widen(ol, oh, iv.float32_affine_widening(zl, zh, wabs, babs))
    return ol, oh


def ibp(net: MLP, lo, hi, pbox: ParamBox | None = None, float32: bool = False):
    """Sound output bounds of the network over the input box (batched)."""
    pre, (hl, hh) = ibp_hidden(net, lo, hi, pbox, float32)
    k = len(net.weights) - 1
    ol, oh = _layer(net, k, hl, hh, pbox, float32, nonneg=True)
    return ol, oh, pre


def ibp_input_gradient(net: MLP, pre, lo=None, hi=None):
    """Interval enclosure of the Clarke gradient d y / d s of a scalar-output network.

    `pre` are the pre-activation bounds from `ibp` over the same box [lo, hi] (the box is
    needed only for the energy feature). Unstable ReLUs get derivative [0, 1].
    Returns (g_lo, g_hi) with shape (N, 2), w.r.t. the raw state.
    """
    w_out = net.weights[-1]
    assert w_out.shape[0] == 1, "gradient enclosure implemented for scalar outputs"
    n = pre[0][0].shape[0]
    gl = np.broadcast_to(w_out[0], (n, w_out.shape[1])).copy()
    gh = gl.copy()
    for k in range(len(net.weights) - 2, -1, -1):
        pl, ph = pre[k]
        mlo = np.where(pl > 0, 1.0, 0.0)
        mhi = np.where(ph < 0, 0.0, 1.0)
        gl, gh = iv.mul(gl, gh, mlo, mhi)
        # g <- W_k^T g  (row-vector form: g @ W_k)
        w = net.weights[k]
        gl, gh = point_affine_mr(gl, gh, w.T, np.zeros(w.shape[1]))
    # chain rule through the input features (the task ID is constant: no derivative)
    if net.n_tasks:
        gl, gh = gl[:, :-net.n_tasks], gh[:, :-net.n_tasks]
    if net.energy:
        ezl, ezh = gl[:, 2], gh[:, 2]  # dy/dH_hat
        gl, gh = gl[:, :2], gh[:, :2]
    gl = iv.down(gl / net.in_scale)
    gh = iv.up(gh / net.in_scale)
    if net.energy:
        # dH/dx = g cos(3x), dH/dv = v; then divide by H_SCALE
        tl, th = iv.scale(lo[:, 0], hi[:, 0], 3.0)
        cl, ch = iv.cos_interval(tl, th)
        dhx = iv.scale(*iv.scale(cl, ch, GRAVITY), 1.0 / H_SCALE)
        dhv = iv.scale(lo[:, 1], hi[:, 1], 1.0 / H_SCALE)
        # 1/H_SCALE is rounded; widen by a relative ulp to stay sound
        dhx = (iv.down(dhx[0] - np.abs(dhx[0]) * 4 * iv.U64), iv.up(dhx[1] + np.abs(dhx[1]) * 4 * iv.U64))
        dhv = (iv.down(dhv[0] - np.abs(dhv[0]) * 4 * iv.U64), iv.up(dhv[1] + np.abs(dhv[1]) * 4 * iv.U64))
        ax = iv.mul(ezl, ezh, *dhx)
        av = iv.mul(ezl, ezh, *dhv)
        gx = iv.add(gl[:, 0], gh[:, 0], *ax)
        gv = iv.add(gl[:, 1], gh[:, 1], *av)
        gl = np.stack([gx[0], gv[0]], 1)
        gh = np.stack([gx[1], gv[1]], 1)
    return gl, gh


# --------------------------------------------------------------------- policy bounds


def lift_to_task_id(net: MLP, n_tasks: int, task: int) -> MLP:
    """Add one-hot task-ID inputs with zero weights. The lifted network computes exactly the
    same function (and the same float32 values: adding exact zeros changes no float result),
    so every certificate of ``net`` is a certificate of the lifted network for ``task``."""
    assert net.n_tasks == 0
    ws = [w.copy() for w in net.weights]
    ws[0] = np.concatenate([ws[0], np.zeros((ws[0].shape[0], n_tasks))], axis=1)
    return MLP(ws, [b.copy() for b in net.biases], net.in_center.copy(), net.in_scale.copy(),
               dict(net.meta), net.energy, n_tasks, task)


def float32_observation_box(lo, hi):
    """Gymnasium casts the float64 state to float32 (round to nearest, monotone)."""
    return (np.asarray(lo, dtype=np.float32).astype(np.float64),
            np.asarray(hi, dtype=np.float32).astype(np.float64))


def logit_gap_bounds(net: MLP, lo, hi, pbox: ParamBox | None = None, float32: bool = True):
    """Bounds on z_b - z_a for all action pairs over the state box.

    Returns (glo, ghi) with shape (N, A, A); entry [:, a, b] bounds z_b - z_a.
    Gaps are computed directly from the last hidden layer, which is tighter than the
    difference of two logit intervals.
    """
    if float32:
        lo, hi = float32_observation_box(lo, hi)
    _, (hl, hh) = ibp_hidden(net, lo, hi, pbox, float32)
    k = len(net.weights) - 1
    if pbox is None:
        wlo = whi = net.weights[k]
        blo = bhi = net.biases[k]
    else:
        wlo, whi, blo, bhi = pbox.wlo[k], pbox.whi[k], pbox.blo[k], pbox.bhi[k]
    n_act = wlo.shape[0]
    pairs = [(a, b) for a in range(n_act) for b in range(n_act) if a != b]
    dwl = np.stack([iv.down(wlo[b] - whi[a]) for a, b in pairs])
    dwh = np.stack([iv.up(whi[b] - wlo[a]) for a, b in pairs])
    dbl = np.array([iv.down(blo[b] - bhi[a]) for a, b in pairs])
    dbh = np.array([iv.up(bhi[b] - blo[a]) for a, b in pairs])
    gl, gh = iv.interval_affine(hl, hh, dwl, dwh, dbl, dbh, nonneg_input=True)
    if float32:
        wabs = np.maximum(np.abs(wlo), np.abs(whi))
        babs = np.maximum(np.abs(blo), np.abs(bhi))
        e = iv.float32_affine_widening(hl, hh, wabs, babs)  # (N, A) per-logit error
        epair = np.stack([iv.up(e[:, a] + e[:, b]) for a, b in pairs], axis=1)
        gl, gh = _widen(gl, gh, epair)
    n = hl.shape[0]
    glo = np.zeros((n, n_act, n_act))
    ghi = np.zeros((n, n_act, n_act))
    for j, (a, b) in enumerate(pairs):
        glo[:, a, b] = gl[:, j]
        ghi[:, a, b] = gh[:, j]
    return glo, ghi


def softmax_bounds_from_gaps(glo, ghi):
    """p_a = 1 / (1 + sum_{b != a} exp(z_b - z_a)), bounded using the gap intervals."""
    n, n_act, _ = glo.shape
    pl = np.empty((n, n_act))
    pu = np.empty((n, n_act))
    for a in range(n_act):
        s_hi = np.ones(n)
        s_lo = np.ones(n)
        for b in range(n_act):
            if b == a:
                continue
            s_hi = iv.up(s_hi + iv.exp_hi(ghi[:, a, b]))
            s_lo = iv.down(s_lo + iv.exp_lo(glo[:, a, b]))
        pl[:, a] = iv.down(1.0 / s_hi)
        pu[:, a] = iv.up(1.0 / s_lo)
    return np.clip(pl, 0.0, 1.0), np.clip(pu, 0.0, 1.0)


def policy_prob_bounds(net: MLP, lo, hi, pbox: ParamBox | None = None, float32=True,
                       chunk: int = CHUNK):
    """Sound per-action probability bounds over each state box (chunked)."""
    lo = np.atleast_2d(lo)
    hi = np.atleast_2d(hi)
    pls, pus = [], []
    for i in range(0, lo.shape[0], chunk):
        glo, ghi = logit_gap_bounds(net, lo[i:i + chunk], hi[i:i + chunk], pbox, float32)
        pl, pu = softmax_bounds_from_gaps(glo, ghi)
        pls.append(pl)
        pus.append(pu)
    if not pls:
        n_act = net.weights[-1].shape[0]
        return np.zeros((0, n_act)), np.zeros((0, n_act))
    return np.concatenate(pls), np.concatenate(pus)


def policy_probs(net: MLP, s) -> np.ndarray:
    """Float32 softmax policy, mirroring the deployed SB3 network (non-rigorous)."""
    obs = np.asarray(s, dtype=np.float32)
    z = net.forward(obs, dtype=np.float32)
    z = z - z.max(axis=-1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=-1, keepdims=True)
