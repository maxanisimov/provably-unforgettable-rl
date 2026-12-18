"""Sound bounds on the Bellman margin of a neural performance certificate.

For a nonterminal state s and certificate B,

    Q^B(s, a) = -1 + gamma (1 - d(s, a)) B(f(s, a)),
    m(s)      = sum_a pi(a|s) Q^B(s, a) - B(s) = sum_a pi(a|s) D_a(s),
    D_a(s)    = Q^B(s, a) - B(s)                              (uses sum_a pi(a|s) = 1).

Over a region S_i we compute *environment bounds* that do not depend on the policy:

* ``q_lo[i, a]``  <= min_{s in S_i} Q^B(s, a)     (IBP through dynamics and B),
* ``b_hi[i]``     >= max_{s in S_i} B(s),
* ``d_lo[i, a]``  <= min_{s in S_i} D_a(s).

``d_lo`` is the better of two sound bounds: the plain IBP bound q_lo - b_hi (the bound in
the task description), and a mean-value ("centred") bound
D_a(c) - sum_j sup|dD_a/ds_j| r_j that keeps the correlation between B(s) and B(f(s, a)).
The policy enters only through probability bounds [pl, pu] over S_i, and

    m_i = min_{pl <= p <= pu, sum p = 1} sum_a p_a d_lo[i, a] <= min_{s in S_i} m(s).

The environment bounds can therefore be cached and reused for any policy, or for every
policy in a parameter orthotope.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from . import interval as iv
from . import lp
from . import mountain_car as mc
from .cert_task import DEFAULT_TASK, CertTask
from .networks import MLP, ibp, ibp_input_gradient, policy_prob_bounds

CHUNK = 32768


@dataclass
class EnvBounds:
    q_lo: np.ndarray  # (N, A)
    q_hi: np.ndarray  # (N, A)  upper bounds, used only to prove violations
    b_lo: np.ndarray  # (N,)
    b_hi: np.ndarray  # (N,)
    d_lo_ibp: np.ndarray  # (N, A)  q_lo - b_hi
    d_lo: np.ndarray  # (N, A)  max(IBP bound, mean-value bound)

    @staticmethod
    def concat(parts):
        return EnvBounds(*(np.concatenate([getattr(p, f) for p in parts])
                           for f in EnvBounds.__dataclass_fields__))

    def take(self, idx):
        return EnvBounds(*(getattr(self, f)[idx] for f in EnvBounds.__dataclass_fields__))


def _b_bounds(cert: MLP, xl, xh, vl, vh):
    lo = np.stack([xl, vl], axis=1)
    hi = np.stack([xh, vh], axis=1)
    ol, oh, pre = ibp(cert, lo, hi)
    return ol[:, 0], oh[:, 0], (pre, lo, hi)


def _continuation_bounds(cert: MLP, sb: mc.SuccessorBounds, task: CertTask = DEFAULT_TASK):
    """Bounds on (1 - d) B(s') over all successors s' described by `sb`."""
    n = sb.box_valid.shape[0]
    x2l, x2h = sb.x2
    v2l, v2h = sb.v2
    # nonterminal part of the continuing box (closed superset)
    nxl, nxh, nvl, nvh, empty = task.nonterminal_part(x2l, x2h, v2l, v2h)
    bl, bh, pre = _b_bounds(cert, nxl, nxh, nvl, nvh)
    cont_lo = np.full(n, np.inf)
    cont_hi = np.full(n, -np.inf)
    use_box = sb.box_valid & ~sb.term_certain & ~empty
    cont_lo = np.where(use_box, np.minimum(cont_lo, bl), cont_lo)
    cont_hi = np.where(use_box, np.maximum(cont_hi, bh), cont_hi)
    # terminating successors contribute 0
    cont_lo = np.where(sb.term_possible, np.minimum(cont_lo, 0.0), cont_lo)
    cont_hi = np.where(sb.term_possible, np.maximum(cont_hi, 0.0), cont_hi)
    # wall reset to (-1.2, 0): a goal state for some tasks (contributes 0)
    if sb.reset_terminal:
        cont_lo = np.where(sb.reset_possible, np.minimum(cont_lo, 0.0), cont_lo)
        cont_hi = np.where(sb.reset_possible, np.maximum(cont_hi, 0.0), cont_hi)
    elif np.any(sb.reset_possible):
        rl, rh, _ = _b_bounds(cert, *(np.array([v]) for v in (mc.MIN_POS, mc.MIN_POS,
                                                               0.0, 0.0)))
        cont_lo = np.where(sb.reset_possible, np.minimum(cont_lo, rl[0]), cont_lo)
        cont_hi = np.where(sb.reset_possible, np.maximum(cont_hi, rh[0]), cont_hi)
    assert np.all(np.isfinite(cont_lo)) and np.all(np.isfinite(cont_hi))
    return cont_lo, cont_hi, pre, (nxl, nxh, nvl, nvh)


def _q_from_cont(cont_lo, cont_hi):
    q_lo = iv.down(-1.0 + iv.down(mc.GAMMA * cont_lo))
    q_hi = iv.up(-1.0 + iv.up(mc.GAMMA * cont_hi))
    return q_lo, q_hi


def _box_center_radius(lo, hi):
    c = np.clip((lo + hi) * 0.5, lo, hi)  # keep the centre inside the box
    r = iv.up(np.maximum(hi - c, c - lo))
    return c, r


def env_bounds(cert: MLP, boxes: np.ndarray, mean_value: bool = True,
               chunk: int = CHUNK, task: CertTask = DEFAULT_TASK) -> EnvBounds:
    """Policy-independent bounds for each box (rows: xl, xh, vl, vh)."""
    parts = [
        _env_bounds_chunk(cert, boxes[i:i + chunk], mean_value, task)
        for i in range(0, boxes.shape[0], chunk)
    ]
    if not parts:
        z = np.zeros((0, mc.N_ACTIONS))
        return EnvBounds(z, z, z[:, 0], z[:, 0], z, z)
    return EnvBounds.concat(parts)


def _env_bounds_chunk(cert: MLP, boxes, mean_value: bool, task: CertTask) -> EnvBounds:
    xl, xh, vl, vh = boxes.T.astype(np.float64)
    n = xl.shape[0]
    b_lo, b_hi, pre_s = _b_bounds(cert, xl, xh, vl, vh)
    q_lo = np.empty((n, mc.N_ACTIONS))
    q_hi = np.empty((n, mc.N_ACTIONS))
    d_mv = np.full((n, mc.N_ACTIONS), -np.inf)

    if mean_value:
        gs_l, gs_h = ibp_input_gradient(cert, *pre_s)  # dB/ds over the box
        cx, rx = _box_center_radius(xl, xh)
        cv, rv = _box_center_radius(vl, vh)
        bc_lo, bc_hi, _ = _b_bounds(cert, cx, cx, cv, cv)

    for a in range(mc.N_ACTIONS):
        sb = task.successor_bounds(xl, xh, vl, vh, a)
        cont_lo, cont_hi, pre_n, _ = _continuation_bounds(cert, sb, task)
        q_lo[:, a], q_hi[:, a] = _q_from_cont(cont_lo, cont_hi)
        if not mean_value:
            continue
        # Mean-value form, valid where the successor map is continuous on the box and no
        # successor can terminate (so (1 - d) = 1 and Q^B is Lipschitz).
        ok = sb.box_valid & ~sb.reset_possible & ~sb.term_possible
        if not np.any(ok):
            continue
        # D_a at the centre (rigorous, via a degenerate box)
        sbc = task.successor_bounds(cx, cx, cv, cv, a)
        ccont_lo, _, _, _ = _continuation_bounds(cert, sbc, task)
        qc_lo, _ = _q_from_cont(ccont_lo, ccont_lo)
        dc_lo = iv.down(qc_lo - bc_hi)
        # gradient of B over the successor box
        gn_l, gn_h = ibp_input_gradient(cert, *pre_n)
        (jxx, jxv, jvx, jvv) = task.jacobian_bounds(sb)
        # d/ds [B(f(s))] = J^T grad B(f(s))
        tx = iv.add(*iv.mul(*jxx, gn_l[:, 0], gn_h[:, 0]), *iv.mul(*jvx, gn_l[:, 1], gn_h[:, 1]))
        tv = iv.add(*iv.mul(*jxv, gn_l[:, 0], gn_h[:, 0]), *iv.mul(*jvv, gn_l[:, 1], gn_h[:, 1]))
        gdx = iv.sub(*iv.scale(*tx, mc.GAMMA), gs_l[:, 0], gs_h[:, 0])
        gdv = iv.sub(*iv.scale(*tv, mc.GAMMA), gs_l[:, 1], gs_h[:, 1])
        Gx = np.maximum(np.abs(gdx[0]), np.abs(gdx[1]))
        Gv = np.maximum(np.abs(gdv[0]), np.abs(gdv[1]))
        spread = iv.up(iv.up(Gx * rx) + iv.up(Gv * rv))
        # float64-vs-real successor discrepancy (|grad B| * FLOAT_STEP_ERR per coordinate)
        gnx = np.maximum(np.abs(gn_l[:, 0]), np.abs(gn_h[:, 0]))
        gnv = np.maximum(np.abs(gn_l[:, 1]), np.abs(gn_h[:, 1]))
        fl_err = iv.up((gnx + gnv) * task.float_step_err)
        mv = iv.down(dc_lo - iv.up(spread + fl_err))
        d_mv[:, a] = np.where(ok, mv, -np.inf)

    d_ibp = iv.down(q_lo - b_hi[:, None])
    d_lo = np.maximum(d_ibp, d_mv)
    return EnvBounds(q_lo, q_hi, b_lo, b_hi, d_ibp, d_lo)


def margin_lower(eb: EnvBounds, pl, pu, use_mean_value: bool = True):
    d = eb.d_lo if use_mean_value else eb.d_lo_ibp
    return lp.certified_min(pl, pu, d)


def margin_upper_point(cert: MLP, policy: MLP, points: np.ndarray, float32=True,
                       task: CertTask = DEFAULT_TASK):
    """Rigorous *upper* bound on m(s) at individual points (used to prove violations).

    With learned dynamics it bounds m(s) under every model of the confidence set."""
    x, v = points[:, 0], points[:, 1]
    boxes = np.stack([x, x, v, v], axis=1)
    eb = env_bounds(cert, boxes, mean_value=False, task=task)
    pl, pu = policy_prob_bounds(policy, points, points, float32=float32)
    d_hi = iv.up(eb.q_hi - eb.b_lo[:, None])
    return lp.certified_max(pl, pu, d_hi)


def empirical_margin(cert: MLP, policy: MLP, points: np.ndarray, probs=None,
                     task: CertTask = DEFAULT_TASK):
    """Point evaluation of m(s) in float64 (NOT a formal bound; nominal model if learned)."""
    from .networks import policy_probs

    x, v = points[:, 0], points[:, 1]
    if probs is None:
        probs = policy_probs(policy, points).astype(np.float64)
    b = cert.forward(points)[:, 0]
    m = -b
    for a in range(mc.N_ACTIONS):
        x2, v2, done = task.step(x, v, a)
        bn = cert.forward(np.stack([x2, v2], axis=1))[:, 0]
        q = -1.0 + mc.GAMMA * np.where(done, 0.0, bn)
        m = m + probs[:, a] * q
    return m
