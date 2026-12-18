"""A three-task continual sequence on a finite-MDP CartPole (bin resampling over the Gymnasium CartPole-v1 dynamics).

Why a new discretisation. ``discrete_cartpole.py`` aggregates observations of the continuous system, so its cells have
no transition matrix and the certified retention method cannot run on it. Here the cells form a finite MDP: from a
cell the continuous state is drawn uniformly in the cell, one CartPole-v1 Euler step is taken (tau 0.02, force
+-10 N) and the result is binned (``finite_mdp.resampling_kernel``, 500 draws per cell and action, fixed seed). The
estimated table defines the MDP, so it is the exact model. A pole angle beyond 12 degrees or a cart beyond 2.4 m goes
to an absorbing failure sink.

Grid (20,736 cells). Position: 12 equal bins on [-2.4, 2.4]. Cart velocity on [-3, 3], pole angle on [-12 deg,
12 deg] and pole velocity on [-3.5, 3.5]: 12 bins each, geometric with ratio 1.4 (finer near 0); values beyond the
velocity ranges go to the end bins. Finer pole bins matter: resampling forgets the fine state every step, and with
uniform 8-bin pole cells no policy keeps the pole up for long. The binding limit is the cart's position noise (the
pole alone survives 200 steps with probability 1.000 at this grid).

Tasks (cost -1 per step until the goal; the goal absorbs; failure absorbs and costs 2 per remaining step, so falling
is worse than not arriving and balancing pays from the start, as in CartPole-v1; 200-step limit).
"Upright" means the cell's centre has |angle| < 0.06 rad and |pole velocity| < 0.6 rad/s.

    1. left         from rest at the centre (CartPole-v1 start), reach x < -1.2 with the pole upright
    2. right        the same start, reach x > 1.2 with the pole upright
    3. centre_stop  from rest at x in [0.9, 1.5], stop at |x| < 0.6 with |cart velocity| < 1.2, pole upright

Exact transfer (``transfer_matrix``, time-dependent optimal policies; goal probability, row = task evaluated,
column = task optimised): the diagonal is 0.914 / 0.916 / 0.816; the task-2 policy reaches task 1's goal with
probability 0.022; the task-3 policy reaches tasks 1 and 2 with probability 0.090 and 0.373.
"""

from __future__ import annotations

import numpy as np

try:
    from ..finite_mdp import Grid, Task, TaskEnv, TaskModel, geometric_edges, resampling_kernel, transfer_matrix
except ImportError:  # imported as purl.discrete_state_envs.cartpole.continual_mdp from the repo root
    from purl.discrete_state_envs.finite_mdp import (Grid, Task, TaskEnv, TaskModel, geometric_edges,
                                                         resampling_kernel, transfer_matrix)

GRAVITY, MASS_CART, MASS_POLE, HALF_LENGTH, FORCE, TAU = 9.8, 1.0, 0.1, 0.5, 10.0, 0.02
TOTAL_MASS, POLE_MASS_LENGTH = MASS_CART + MASS_POLE, MASS_POLE * HALF_LENGTH
X_LIMIT, THETA_LIMIT = 2.4, 12 * 2 * np.pi / 360
N_ACTIONS = 2
HORIZON = 200
FAIL_COST = 2.0
N_SAMPLES, KERNEL_SEED = 500, 20261108
EDGES = (
    np.linspace(-X_LIMIT, X_LIMIT, 13),
    geometric_edges(3.0, 12, 1.4),
    geometric_edges(THETA_LIMIT, 12, 1.4),
    geometric_edges(3.5, 12, 1.4),
)


def step(state: np.ndarray, action: np.ndarray) -> np.ndarray:
    """One CartPole-v1 step (Euler), vectorised over rows (x, x_dot, theta, theta_dot); action 1 pushes right."""
    x, x_dot, theta, theta_dot = state.T
    force = np.where(action == 1, FORCE, -FORCE)
    cos, sin = np.cos(theta), np.sin(theta)
    temp = (force + POLE_MASS_LENGTH * theta_dot**2 * sin) / TOTAL_MASS
    theta_acc = (GRAVITY * sin - cos * temp) / (HALF_LENGTH * (4.0 / 3.0 - MASS_POLE * cos**2 / TOTAL_MASS))
    x_acc = temp - POLE_MASS_LENGTH * theta_acc * cos / TOTAL_MASS
    return np.stack([x + TAU * x_dot, x_dot + TAU * x_acc, theta + TAU * theta_dot, theta_dot + TAU * theta_acc], 1)


def fails(state: np.ndarray) -> np.ndarray:
    return (np.abs(state[:, 0]) > X_LIMIT) | (np.abs(state[:, 2]) > THETA_LIMIT)


def start_distribution(grid: Grid, x_low: float, x_high: float, n: int = 400_000, seed: int = 1) -> np.ndarray:
    """Cells of x ~ U[x_low, x_high] and the other three variables ~ U[-0.05, 0.05] (the CartPole-v1 start), by
    Monte Carlo with a fixed seed; the failure sink gets probability 0."""
    rng = np.random.default_rng(seed)
    state = np.stack([rng.uniform(x_low, x_high, n)] + [rng.uniform(-0.05, 0.05, n) for _ in range(3)], 1)
    return np.bincount(grid.cells_of(state), minlength=grid.n_cells + 1) / n


class CartPoleSequence:
    """The grid, the kernel and the three tasks."""

    name = "cartpole"
    n_actions = N_ACTIONS
    horizon = HORIZON

    def __init__(self) -> None:
        self.grid = Grid(EDGES)
        self.P = resampling_kernel(self.grid, step, N_ACTIONS, N_SAMPLES, KERNEL_SEED, fails=fails)
        self.n_states = self.grid.n_cells + 1  # + failure sink
        x, x_dot, theta, theta_dot = (np.append(self.grid.mid[:, d], np.nan) for d in range(4))
        sink = np.zeros(self.n_states, dtype=bool)
        sink[-1] = True
        with np.errstate(invalid="ignore"):
            upright = (np.abs(theta) < 0.06) & (np.abs(theta_dot) < 0.6)
            left, right = (x < -1.2) & upright, (x > 1.2) & upright
            centre = (np.abs(x) < 0.6) & (np.abs(x_dot) < 1.2) & upright
        centre_start = start_distribution(self.grid, -0.05, 0.05)
        self.tasks = [
            Task("left", "From rest at the centre, reach x < -1.2 with the pole upright.", left, sink, centre_start,
                 FAIL_COST),
            Task("right", "From rest at the centre, reach x > 1.2 with the pole upright.", right, sink, centre_start,
                 FAIL_COST),
            Task("centre_stop", "From rest at x in [0.9, 1.5], stop at |x| < 0.6 with |cart velocity| < 1.2, upright.",
                 centre, sink, start_distribution(self.grid, 0.9, 1.5), FAIL_COST),
        ]

    def features(self) -> np.ndarray:
        """Scaled bin indices per state; the failure sink gets -1 in every column (it is never acted in)."""
        return np.vstack([self.grid.features(), -np.ones((1, 4), dtype=np.float32)])

    def env(self, k: int, failure_discount: float | None = None) -> TaskEnv:
        return TaskEnv(self.P, self.tasks[k], N_ACTIONS, HORIZON, failure_discount)

    def model(self, k: int) -> TaskModel:
        return TaskModel(self.P, self.tasks[k], N_ACTIONS, HORIZON)


if __name__ == "__main__":
    import time

    t0 = time.time()
    seq = CartPoleSequence()
    print(f"kernel {seq.P.shape}, nnz {seq.P.nnz}, built in {time.time() - t0:.0f} s")
    M, G = transfer_matrix(seq.P, seq.tasks, N_ACTIONS, HORIZON)
    for k, t in enumerate(seq.tasks):
        print(f"{t.name:12s}", "  ".join(f"{M[k, j]:7.1f} / {G[k, j]:.3f}" for j in range(len(seq.tasks))))
