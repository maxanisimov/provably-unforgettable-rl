"""The probability-box linear programme  min_p sum_a p_a q_a  s.t.  pl <= p <= pu, sum p = 1.

`greedy_min` solves it by greedy probability-mass allocation: start from p = pl and give
the remaining mass 1 - sum(pl) to actions in increasing order of q, each up to its upper
bound. Its float result is not by itself a rigorous bound, so the certified value comes
from LP duality: for *every* real lambda,

    sum_a p_a q_a = lambda + sum_a p_a (q_a - lambda)
                 >= lambda + sum_a min(pl_a (q_a - lambda), pu_a (q_a - lambda)).

The right-hand side is a concave piecewise-linear function of lambda with kinks at the q_a,
and its maximum equals the LP optimum (strong duality); the maximising lambda is the q of
the action that receives the last unit of mass in the greedy solution. We evaluate it at
every lambda in {q_a} with directed rounding and keep the best value, which is both rigorous
and tight.
"""

from __future__ import annotations

import numpy as np

from . import interval as iv


def greedy_min(pl, pu, q):
    """Primal greedy solution. Returns (value, p) in plain float arithmetic."""
    pl, pu, q = (np.atleast_2d(np.asarray(t, dtype=np.float64)) for t in (pl, pu, q))
    order = np.argsort(q, axis=1, kind="stable")
    p = pl.copy()
    remaining = 1.0 - pl.sum(axis=1)
    rows = np.arange(q.shape[0])
    for j in range(q.shape[1]):
        a = order[:, j]
        give = np.clip(np.minimum(remaining, pu[rows, a] - pl[rows, a]), 0.0, None)
        p[rows, a] += give
        remaining = remaining - give
    return (p * q).sum(axis=1), p


def _dual_lower(pl, pu, q, lam):
    dl = iv.down(q - lam[:, None])
    dh = iv.up(q - lam[:, None])
    # min over p in [pl, pu], d in [dl, dh] of p * d
    t = np.minimum(np.minimum(pl * dl, pl * dh), np.minimum(pu * dl, pu * dh))
    t = iv.down(t)
    s = np.zeros(q.shape[0])
    for a in range(q.shape[1]):
        s = iv.down(s + t[:, a])
    return iv.down(lam + s)


def _dual_upper(pl, pu, q, lam):
    dl = iv.down(q - lam[:, None])
    dh = iv.up(q - lam[:, None])
    t = np.maximum(np.maximum(pl * dl, pl * dh), np.maximum(pu * dl, pu * dh))
    t = iv.up(t)
    s = np.zeros(q.shape[0])
    for a in range(q.shape[1]):
        s = iv.up(s + t[:, a])
    return iv.up(lam + s)


def certified_min(pl, pu, q_lo):
    """Rigorous lower bound on min_p sum p_a q_a for all q >= q_lo and feasible p."""
    pl, pu, q_lo = (np.atleast_2d(np.asarray(t, dtype=np.float64)) for t in (pl, pu, q_lo))
    best = np.full(q_lo.shape[0], -np.inf)
    for a in range(q_lo.shape[1]):
        best = np.maximum(best, _dual_lower(pl, pu, q_lo, q_lo[:, a]))
    return best


def certified_max(pl, pu, q_hi):
    """Rigorous upper bound on max_p sum p_a q_a for all q <= q_hi and feasible p."""
    pl, pu, q_hi = (np.atleast_2d(np.asarray(t, dtype=np.float64)) for t in (pl, pu, q_hi))
    best = np.full(q_hi.shape[0], np.inf)
    for a in range(q_hi.shape[1]):
        best = np.minimum(best, _dual_upper(pl, pu, q_hi, q_hi[:, a]))
    return best
