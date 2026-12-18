"""Gymnasium MountainCar-v0 dynamics: a vectorised float64 replica and sound interval bounds.

The certified task is the *infinite-horizon* discounted MDP with goal termination:

* state (x, v) in [-1.2, 0.6] x [-0.07, 0.07], three actions {0: left, 1: none, 2: right};
* deterministic transitions exactly as in ``gymnasium.envs.classic_control.MountainCarEnv``
  (cosine gravity, velocity and position clipping, velocity reset at the left wall);
* reward -1 on every transition, including the terminating one;
* termination when x' >= 0.5 and v' >= 0;
* discount gamma = 0.99 and *no* 200-step time limit.

The standard Gymnasium benchmark instead reports the undiscounted return of an episode
truncated after 200 steps. The two are different objectives; see the README.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from . import interval as iv

# Constants exactly as in gymnasium/envs/classic_control/mountain_car.py (v1.x).
MIN_POS = -1.2
MAX_POS = 0.6
MAX_SPEED = 0.07
GOAL_POS = 0.5
GOAL_VEL = 0.0
FORCE = 0.001
GRAVITY = 0.0025
GAMMA = 0.99
N_ACTIONS = 3
INIT_POS_LOW, INIT_POS_HIGH = -0.6, -0.4

# Bounds on |float64 step - real-arithmetic step| per coordinate, derived in the README
# (about 2e-16 in x and 2e-17 in v); we use a 5x margin. Only the mean-value form needs
# them, because interval enclosures already contain the float64 result.
FLOAT_STEP_ERR = 1e-15

STATE_LOW = np.array([MIN_POS, -MAX_SPEED])
STATE_HIGH = np.array([MAX_POS, MAX_SPEED])
# Fixed affine input normalisation shared by the policy and the certificate:
# s_hat = (s - CENTER) / HALF_WIDTH maps the state box onto [-1, 1]^2.
CENTER = np.array([-0.3, 0.0])
HALF_WIDTH = np.array([0.9, 0.07])


# --------------------------------------------------------------------- point dynamics


def step(x, v, a, exact_libm: bool = False):
    """Vectorised float64 replica of MountainCarEnv.step (same operation order).

    Returns (x', v', terminated). With exact_libm=True the cosine is math.cos, which makes
    the trajectory bit-identical to Gymnasium; np.cos can differ in the last ulp.
    """
    x = np.asarray(x, dtype=np.float64)
    v = np.asarray(v, dtype=np.float64)
    a = np.asarray(a)
    t = 3 * x
    c = np.vectorize(math.cos, otypes=[np.float64])(t) if exact_libm else np.cos(t)
    v = v + ((a - 1) * FORCE + c * (-GRAVITY))
    v = np.clip(v, -MAX_SPEED, MAX_SPEED)
    x = x + v
    x = np.clip(x, MIN_POS, MAX_POS)
    v = np.where((x == MIN_POS) & (v < 0), 0.0, v)
    done = (x >= GOAL_POS) & (v >= GOAL_VEL)
    return x, v, done


def is_terminal(x, v):
    return (np.asarray(x) >= GOAL_POS) & (np.asarray(v) >= GOAL_VEL)


def sample_initial_states(n: int, rng: np.random.Generator):
    x = rng.uniform(INIT_POS_LOW, INIT_POS_HIGH, size=n)
    return x, np.zeros(n)


def normalise(s):
    return (np.asarray(s, dtype=np.float64) - CENTER) / HALF_WIDTH


# -------------------------------------------------------------------- box utilities


def nonterminal_part(xl, xh, vl, vh):
    """Closed box enclosing (box minus terminal set), and a mask of boxes that are empty.

    The terminal set is {x >= 0.5, v >= 0}. A box with vl >= 0 keeps x <= 0.5; a box with
    xl >= 0.5 keeps v <= 0. Boxes straddling both edges are returned unchanged (superset).
    """
    xl, xh, vl, vh = (np.asarray(t, dtype=np.float64) for t in (xl, xh, vl, vh))
    empty = (xl >= GOAL_POS) & (vl >= GOAL_VEL)
    xh2 = np.where(vl >= GOAL_VEL, np.minimum(xh, GOAL_POS), xh)
    vh2 = np.where(xl >= GOAL_POS, np.minimum(vh, GOAL_VEL), vh)
    return xl, xh2, vl, vh2, empty


@dataclass
class SuccessorBounds:
    """Sound enclosure of the successors of every state in a box under one action.

    The successor set is covered by (i) the "continuing" box [x2], [v2] (states that are
    not reset at the wall) and (ii) the reset point (-1.2, 0) where `reset_possible`.
    """

    x2: tuple
    v2: tuple
    box_valid: np.ndarray  # False where every state is reset (box branch is empty)
    reset_possible: np.ndarray
    term_possible: np.ndarray  # some successor in the box branch may terminate
    term_certain: np.ndarray  # every successor in the box branch terminates
    # Jacobian ingredients (only meaningful for the box branch)
    sigma: tuple  # d v1 / d x = 3 g sin(3x)
    kv: tuple  # derivative of the velocity clip, in {1}, {0} or [0, 1]
    kx: tuple  # derivative of the position clip
    reset_terminal: bool = False  # the reset state (-1.2, 0) is a goal state


def _clip_derivative(lo, hi, lower, upper):
    inside = (lo > lower) & (hi < upper)
    outside = (lo > upper) | (hi < lower)
    klo = np.where(inside, 1.0, 0.0)
    khi = np.where(outside, 0.0, 1.0)
    return klo, khi


def successor_bounds(xl, xh, vl, vh, action: int, increment=None, goal=None,
                     reset_terminal: bool = False) -> SuccessorBounds:
    """Interval image of the box [xl, xh] x [vl, vh] under MountainCar-v0 with `action`.

    Mirrors the float64 operation order of Gymnasium, so the enclosure contains both the
    exact real-arithmetic successor and the float64 successor.

    Optional hooks (``cert_task.CertTask``) replace the task-specific parts; the defaults are
    exactly MountainCar-v0:

    * ``increment``: object with ``bounds(xl, xh, action)`` enclosing the velocity increment
      g_a(x) = v1 - v over [xl, xh] and ``derivative_bounds(xl, xh, action)`` enclosing its
      (Clarke) derivative, instead of force - gravity cos(3x);
    * ``goal``: closed goal box (``cert_task.GoalBox``) instead of {x >= 0.5, v >= 0};
    * ``reset_terminal``: the wall-reset state (-1.2, 0) lies in the goal set.
    """
    xl, xh, vl, vh = (np.asarray(t, dtype=np.float64) for t in (xl, xh, vl, vh))
    if increment is None:
        tl, th = iv.scale(xl, xh, 3.0)
        cl, ch = iv.cos_interval(tl, th)
        gl, gh = iv.scale(cl, ch, -GRAVITY)
        force = (action - 1) * FORCE  # exact: 0 or +-FORCE
        il, ih = iv.add(gl, gh, force, force)
    else:
        il, ih = increment.bounds(xl, xh, action)
    v1l, v1h = iv.add(vl, vh, il, ih)
    v2l, v2h = iv.clip(v1l, v1h, -MAX_SPEED, MAX_SPEED)
    x1l, x1h = iv.add(xl, xh, v2l, v2h)
    x2l, x2h = iv.clip(x1l, x1h, MIN_POS, MAX_POS)

    reset_possible = (x1l <= MIN_POS) & (v2l < 0)
    reset_certain = (x1h <= MIN_POS) & (v2h < 0)
    box_valid = ~reset_certain
    if goal is None:
        term_possible = (x2h >= GOAL_POS) & (v2h >= GOAL_VEL) & box_valid
        term_certain = (x2l >= GOAL_POS) & (v2l >= GOAL_VEL) & box_valid
    else:
        term_possible = goal.intersects(x2l, x2h, v2l, v2h) & box_valid
        term_certain = goal.contains_box(x2l, x2h, v2l, v2h) & box_valid

    if increment is None:
        sl, sh = iv.sin_interval(tl, th)
        three_g = (iv.down(3.0 * GRAVITY), iv.up(3.0 * GRAVITY))
        sigma = iv.mul(sl, sh, *three_g)
    else:
        sigma = increment.derivative_bounds(xl, xh, action)
    kv = _clip_derivative(v1l, v1h, -MAX_SPEED, MAX_SPEED)
    kx = _clip_derivative(x1l, x1h, MIN_POS, MAX_POS)
    return SuccessorBounds(
        x2=(x2l, x2h),
        v2=(v2l, v2h),
        box_valid=box_valid,
        reset_possible=reset_possible,
        term_possible=term_possible,
        term_certain=term_certain,
        sigma=sigma,
        kv=kv,
        kx=kx,
        reset_terminal=reset_terminal,
    )


def jacobian_bounds(sb: SuccessorBounds):
    """Interval Jacobian d(x2, v2)/d(x, v) of the box branch (clip kinks -> [0, 1]).

    Returns ((dx2dx), (dx2dv), (dv2dx), (dv2dv)) as (lo, hi) pairs.
    """
    dv2dx = iv.mul(*sb.kv, *sb.sigma)
    dv2dv = sb.kv
    dx1dx = iv.add(1.0, 1.0, *dv2dx)
    dx2dx = iv.mul(*sb.kx, *dx1dx)
    dx2dv = iv.mul(*sb.kx, *dv2dv)
    return dx2dx, dx2dv, dv2dx, dv2dv
