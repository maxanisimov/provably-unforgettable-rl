"""Exact transition kernel of the bin-resampling MountainCar (Voloshin et al., 2022).

From state s (position bin i, velocity bin j) under action a, the environment
draws (x, v) uniformly on the bin rectangle, applies one MountainCar-v0 step and
bins the result, so

    P(s' | s, a) = area{(x, v) in bin s : step(x, v, a) lands in bin s'} / area(bin s).

For a fixed x the step only shifts velocity: w = v + c(x) with
c(x) = (a - 1) F - G cos(3x), then v' = clip(w, -V, V), x' = clip(x + v', -1.2, 0.6),
and v' = 0 if the car hits the left wall. The velocities reaching a successor
therefore form one interval in w. Its ends are velocity edges (constants),
position edge - x (lines) or velocity edge + c(x), so its length is piecewise
alpha + beta x + gamma cos(3x). Between breakpoints this integrates in closed
form. Breakpoints are where two such functions cross:

- line = constant:     x = X_e - V_f, closed form;
- curve = constant:    cos(3x) = k, solved with arccos;
- line = curve:        x - G cos(3x) = t, a strictly increasing function
                       (3G < 1), solved by bisection to float64 resolution.

The result is exact for the real-arithmetic model up to float64 rounding (about
1e-15 per entry). The float64 simulator differs from that model only on events
within ~1e-16 of a bin edge. Left-wall contact sends the car to position bin 0
with v' = 0, exactly as ``DiscreteMountainCarEnv.step`` does; the contact
probability is also returned on its own.
"""

from __future__ import annotations

from typing import Any

import numpy as np

try:  # imported as purl.discrete_state_envs.mountain_car.exact_transitions
    from . import discrete_mountain_car as _dmc
except ImportError:  # imported from inside this folder, like the tests and example.py
    import discrete_mountain_car as _dmc

FORCE, GRAVITY = _dmc.FORCE, _dmc.GRAVITY
V_MAX, X_MIN = _dmc.MAX_SPEED, _dmc.MIN_POSITION


def _increasing_roots(
    targets: np.ndarray, x1: float, x2: float, gravity: float
) -> np.ndarray:
    """Solve x - G cos(3x) = t on [x1, x2] for each t, by bisection."""
    lo = np.full(targets.shape, x1)
    hi = np.full(targets.shape, x2)
    for _ in range(80):
        mid = 0.5 * (lo + hi)
        below = mid - gravity * np.cos(3 * mid) < targets
        lo = np.where(below, mid, lo)
        hi = np.where(below, hi, mid)
    return 0.5 * (lo + hi)


def _breakpoints(
    x1: float,
    x2: float,
    base: float,
    gravity: float,
    x_edges: np.ndarray,
    v_edges: np.ndarray,
) -> np.ndarray:
    """Sorted x in [x1, x2] where any two interval-end functions can cross."""
    points = [np.array([x1, x2]), (x_edges[:, None] - v_edges[None, :]).ravel()]
    k = ((v_edges[:, None] + base - v_edges[None, :]) / gravity).ravel()
    theta = np.arccos(k[np.abs(k) <= 1.0])
    for n in (-1, 0):
        points.extend(((theta + 2 * np.pi * n) / 3, (-theta + 2 * np.pi * n) / 3))
    t = (x_edges[:, None] - v_edges[None, :] - base).ravel()
    h1, h2 = x1 - gravity * np.cos(3 * x1), x2 - gravity * np.cos(3 * x2)
    points.append(_increasing_roots(t[(t >= h1) & (t <= h2)], x1, x2, gravity))
    x = np.concatenate(points)
    return np.unique(x[(x >= x1) & (x <= x2)])


# An interval end is (value at the sub-interval midpoint, alpha, beta, gamma) for
# alpha + beta x + gamma cos(3x); infinite ends carry zero coefficients.
def _function(value, alpha=0.0, beta=0.0, gamma=0.0):
    value = np.asarray(value, dtype=np.float64)
    finite = np.isfinite(value)
    return (
        value,
        np.where(finite, alpha, 0.0),
        np.where(finite, beta, 0.0),
        np.where(finite, gamma, 0.0),
    )


def _pick(first, second, take_first):
    return tuple(np.where(take_first, f, s) for f, s in zip(first, second))


def _maximum(first, second):
    return _pick(first, second, first[0] >= second[0])


def _minimum(first, second):
    return _pick(first, second, first[0] <= second[0])


def _clip_preimage_end(edge: np.ndarray, mid: np.ndarray, *, lower: bool):
    """End of {w : clip(w, -V, V) >= edge - x} (lower) or {... < edge - x} (upper)."""
    p = edge - mid
    if lower:
        value = np.where(p <= -V_MAX, -np.inf, np.where(p > V_MAX, np.inf, p))
    else:
        value = np.where(p > V_MAX, np.inf, np.where(p <= -V_MAX, -np.inf, p))
    return _function(value, alpha=edge, beta=-1.0)


def _integrate(lower, upper, integrals) -> np.ndarray:
    """Integral of max(0, upper - lower) over each sub-interval."""
    i0, i1, ic = integrals
    value = (
        (upper[1] - lower[1]) * i0 + (upper[2] - lower[2]) * i1 + (upper[3] - lower[3]) * ic
    )
    return np.where(upper[0] > lower[0], value, 0.0)


def exact_transition_matrix(
    env: Any, *, sparse: bool = False, return_contact: bool = False
) -> Any:
    """Exact ``P(s' | s, a)`` of a ``DiscreteMountainCarEnv`` or a task environment.

    Same layout as ``env.estimate_transition_matrix``: a dense array of shape
    ``(n_states, n_actions, n_states)``, or with ``sparse=True`` a
    ``scipy.sparse.csr_matrix`` of shape ``(n_states * n_actions, n_states)``
    whose row ``s * n_actions + a`` is ``P(. | s, a)``. Goal rows are absorbing
    self-loops.

    With ``return_contact=True`` also returns ``contact`` of shape
    ``(n_states, n_actions)``: the probability that the step hits the left wall
    (``info["hit_left_wall"]``). That mass is already included in ``P`` at the
    state with position bin 0 and the velocity bin of v = 0.
    """
    S, A = env.n_states, env.n_actions
    n_x, n_v = env.n_position_bins, env.n_velocity_bins
    # Task environments (continual_tasks.py) carry their own engine force and gravity.
    force = float(getattr(env, "force", FORCE))
    gravity = float(getattr(env, "gravity", GRAVITY))
    if not 0.0 < 3.0 * gravity < 1.0:
        raise ValueError("The breakpoint solver needs 0 < 3 * gravity < 1.")
    x_edges = np.asarray(env.position_edges, dtype=np.float64)
    v_edges = np.asarray(env.velocity_edges, dtype=np.float64)
    wall_state = int(env.discretize_state(X_MIN, 0.0))
    P = np.zeros((S, A, S))
    contact = np.zeros((S, A))

    # Velocity condition on the successor bin j' (edge bins absorb the clipped atoms).
    a_v = np.where(np.arange(n_v) == 0, -np.inf, v_edges[:-1])
    b_v = np.where(np.arange(n_v) == n_v - 1, np.inf, v_edges[1:])
    source_area_v = np.diff(v_edges)

    for i in range(n_x):
        x1, x2 = float(x_edges[i]), float(x_edges[i + 1])
        # Successor position bins reachable with |v'| <= V, padded by one bin.
        reach_lo = max(x1 - V_MAX, X_MIN)
        reach_hi = min(x2 + V_MAX, float(x_edges[-1]))
        i_next = np.arange(
            max(0, np.searchsorted(x_edges, reach_lo, side="right") - 2),
            min(n_x, np.searchsorted(x_edges, reach_hi, side="right") + 1),
        )
        pl = x_edges[i_next]
        ph = np.where(i_next == n_x - 1, np.inf, x_edges[np.minimum(i_next + 1, n_x)])
        for a in range(A):
            base = (a - 1) * force
            xs = _breakpoints(x1, x2, base, gravity, x_edges, v_edges)
            lo_k, hi_k = xs[:-1], xs[1:]
            mid = 0.5 * (lo_k + hi_k)
            width = hi_k - lo_k
            integrals = (
                width,  # integral of 1
                width * mid,  # integral of x
                (2.0 / 3.0) * np.cos(3 * mid) * np.sin(1.5 * width),  # of cos(3x)
            )
            c_mid = base - gravity * np.cos(3 * mid)
            # Axes: (sub-interval k, source velocity bin j, successor i', successor j').
            K = mid.size
            mid4 = mid[:, None, None, None]
            int4 = tuple(arr[:, None, None, None] for arr in integrals)
            source_lo = _function(
                (v_edges[:-1][None, :] + c_mid[:, None])[:, :, None, None],
                alpha=(v_edges[:-1] + base)[None, :, None, None],
                gamma=-gravity,
            )
            source_hi = _function(
                (v_edges[1:][None, :] + c_mid[:, None])[:, :, None, None],
                alpha=(v_edges[1:] + base)[None, :, None, None],
                gamma=-gravity,
            )
            position_lo = _clip_preimage_end(pl[None, None, :, None], mid4, lower=True)
            position_hi = _clip_preimage_end(ph[None, None, :, None], mid4, lower=False)
            velocity_lo = _function(
                np.broadcast_to(a_v[None, None, None, :], (K, 1, 1, n_v)), alpha=a_v
            )
            velocity_hi = _function(
                np.broadcast_to(b_v[None, None, None, :], (K, 1, 1, n_v)), alpha=b_v
            )
            lower = _maximum(_maximum(position_lo, velocity_lo), source_lo)
            upper = _minimum(_minimum(position_hi, velocity_hi), source_hi)
            mass = _integrate(lower, upper, int4).sum(axis=0)  # (j, i', j')
            area = (x2 - x1) * source_area_v
            mass /= area[:, None, None]
            # Left-wall contact: clip(w) <= -1.2 - x, possible only while -1.2 - x >= -V.
            q_value = np.where(X_MIN - mid >= -V_MAX, X_MIN - mid, -np.inf)
            q = _function(q_value[:, None, None, None], alpha=X_MIN, beta=-1.0)
            wall = _integrate(source_lo, _minimum(q, source_hi), int4)
            wall = wall[:, :, 0, 0].sum(axis=0) / area  # (j,)
            for j in range(n_v):
                s = i * n_v + j
                if env.goal_states[s]:
                    continue
                successors = (i_next[:, None] * n_v + np.arange(n_v)[None, :]).ravel()
                P[s, a, successors] += mass[j].ravel()
                P[s, a, wall_state] += wall[j]
                contact[s, a] = wall[j]
    goal = np.flatnonzero(env.goal_states)
    P[goal, :, goal] = 1.0
    # A certain transition can integrate to 1 + 2e-16; keep entries in [0, 1].
    np.clip(P, 0.0, 1.0, out=P)
    np.clip(contact, 0.0, 1.0, out=contact)
    if sparse:
        from scipy.sparse import csr_matrix

        P = csr_matrix(P.reshape(S * A, S))
    return (P, contact) if return_contact else P
