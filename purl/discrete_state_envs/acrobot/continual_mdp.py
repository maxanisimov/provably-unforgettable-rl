"""A three-task continual sequence on a finite-MDP Acrobot (deterministic midpoint dynamics of Gymnasium Acrobot-v1).

Why a new discretisation. ``discrete_acrobot.py`` tile-codes observations of the continuous system, so its cells have
no transition matrix and the certified retention method cannot run on it. Here the state (theta1, theta2, dtheta1,
dtheta2) is cut into 16 x 16 x 14 x 14 = 50,176 cells and the next cell is the cell of one Acrobot-v1 step (RK4 over
dt = 0.2, "book" dynamics, torque -1 / 0 / +1, angles wrapped, velocities bounded) from the cell's centre
(``finite_mdp.midpoint_kernel``). This finite MDP is its own exact model.

Why midpoint, not bin resampling. Resampling the state uniformly in a cell every step injects energy near the hanging
rest state at every affordable resolution: with zero torque the tip swings above the line with probability 0.999 even
at 65,536 cells, so swinging up becomes trivial and no swing task can be forgotten. The midpoint dynamics inject
nothing (zero torque never swings up); only 0.3% of the transitions are self-loops at this grid.

Grid. Angles: 16 equal bins on [-pi, pi). Velocities: 14 bins each, geometric with ratio 1.4 on [-4 pi, 4 pi] and
[-9 pi, 9 pi] (finer near 0).

Tasks (cost -1 per step until the goal, goal absorbing, 200-step limit). Tip height h = -cos(t1) - cos(t1 + t2) and
tip abscissa x = sin(t1) + sin(t1 + t2), at the cell's centre.

    1. up_left   from the Acrobot-v1 start (hanging, all variables U[-0.1, 0.1]), raise the tip (h > 1) on the left
                 (x < -0.3); raising it on the right (x > 0.3) is an absorbing failure
    2. up_right  the mirror image
    3. rest      from rest with link 1 horizontal (t1 ~ pi/2 +- 0.1, the rest U[-0.1, 0.1]), come to rest hanging:
                 |t1| < 0.8, |t2| < 1.2, |dt1| < 2, |dt2| < 4

Exact transfer (time-dependent optimal policies, zero torque at goal states): every task's optimal policy reaches its
own goal with probability 1. The swing-up policies reach each other's goal with probability 0, and the rest goal with
0.06; the rest policy reaches neither swing-up goal.
"""

from __future__ import annotations

import numpy as np

try:
    from ..finite_mdp import (Grid, Task, TaskEnv, TaskModel, geometric_edges, midpoint_kernel, resampling_kernel,
                              transfer_matrix)
except ImportError:
    from purl.discrete_state_envs.finite_mdp import (Grid, Task, TaskEnv, TaskModel, geometric_edges,
                                                         midpoint_kernel, resampling_kernel, transfer_matrix)

LINK_LENGTH_1, LINK_MASS_1, LINK_MASS_2 = 1.0, 1.0, 1.0
LINK_COM_POS_1, LINK_COM_POS_2, LINK_MOI = 0.5, 0.5, 1.0
GRAVITY, DT = 9.8, 0.2
MAX_VEL_1, MAX_VEL_2 = 4 * np.pi, 9 * np.pi
N_ACTIONS = 3
HORIZON = 200
NEUTRAL_ACTION = 1  # zero torque
EDGES = (
    np.linspace(-np.pi, np.pi, 17),
    np.linspace(-np.pi, np.pi, 17),
    geometric_edges(MAX_VEL_1, 14, 1.4),
    geometric_edges(MAX_VEL_2, 14, 1.4),
)


def _dsdt(s: np.ndarray, torque: np.ndarray) -> np.ndarray:
    """Acrobot-v1 ``_dsdt`` (book), vectorised over rows."""
    m1, m2, l1, lc1, lc2, I1, I2, g = (LINK_MASS_1, LINK_MASS_2, LINK_LENGTH_1, LINK_COM_POS_1, LINK_COM_POS_2,
                                       LINK_MOI, LINK_MOI, GRAVITY)
    t1, t2, dt1, dt2 = s.T
    d1 = m1 * lc1**2 + m2 * (l1**2 + lc2**2 + 2 * l1 * lc2 * np.cos(t2)) + I1 + I2
    d2 = m2 * (lc2**2 + l1 * lc2 * np.cos(t2)) + I2
    phi2 = m2 * lc2 * g * np.cos(t1 + t2 - np.pi / 2.0)
    phi1 = (-m2 * l1 * lc2 * dt2**2 * np.sin(t2) - 2 * m2 * l1 * lc2 * dt2 * dt1 * np.sin(t2)
            + (m1 * lc1 + m2 * l1) * g * np.cos(t1 - np.pi / 2) + phi2)
    ddt2 = (torque + d2 / d1 * phi1 - m2 * l1 * lc2 * dt1**2 * np.sin(t2) - phi2) / (m2 * lc2**2 + I2 - d2**2 / d1)
    ddt1 = -(d2 * ddt2 + phi1) / d1
    return np.stack([dt1, dt2, ddt1, ddt2], 1)


def step(state: np.ndarray, action: np.ndarray) -> np.ndarray:
    """One Acrobot-v1 step: RK4 over DT with torque action - 1, angles wrapped to [-pi, pi), velocities bounded."""
    torque = np.asarray(action, dtype=np.float64) - 1.0
    k1 = _dsdt(state, torque)
    k2 = _dsdt(state + DT / 2 * k1, torque)
    k3 = _dsdt(state + DT / 2 * k2, torque)
    k4 = _dsdt(state + DT * k3, torque)
    nxt = state + DT / 6.0 * (k1 + 2 * k2 + 2 * k3 + k4)
    nxt[:, :2] = (nxt[:, :2] + np.pi) % (2 * np.pi) - np.pi
    nxt[:, 2] = np.clip(nxt[:, 2], -MAX_VEL_1, MAX_VEL_1)
    nxt[:, 3] = np.clip(nxt[:, 3], -MAX_VEL_2, MAX_VEL_2)
    return nxt


def start_distribution(grid: Grid, theta1: float, n: int = 400_000, seed: int = 1) -> np.ndarray:
    """Cells of theta1 ~ U[theta1 - 0.1, theta1 + 0.1] and the other variables ~ U[-0.1, 0.1], by Monte Carlo."""
    rng = np.random.default_rng(seed)
    state = np.stack([rng.uniform(theta1 - 0.1, theta1 + 0.1, n)] + [rng.uniform(-0.1, 0.1, n) for _ in range(3)], 1)
    return np.bincount(grid.cells_of(state), minlength=grid.n_cells) / n


class AcrobotSequence:
    """The grid, the kernel and the three tasks."""

    name = "acrobot"
    n_actions = N_ACTIONS
    horizon = HORIZON

    def __init__(self, angle_bins: int = 16, velocity_bins: int = 14, kernel: str = "midpoint",
                 n_samples: int = 50, kernel_seed: int = 20261113) -> None:
        """The default grid is EDGES (16 x 16 x 14 x 14) with the deterministic midpoint kernel; finer grids keep the
        same edge construction (uniform angles, geometric velocities with ratio 1.4). ``kernel="resampling"`` uses the
        Voloshin bin-resampling kernel instead (``n_samples`` continuous states per cell and action, Monte Carlo)."""
        self.angle_bins, self.velocity_bins, self.kernel = int(angle_bins), int(velocity_bins), kernel
        edges = EDGES if (angle_bins, velocity_bins) == (16, 14) else (
            np.linspace(-np.pi, np.pi, angle_bins + 1), np.linspace(-np.pi, np.pi, angle_bins + 1),
            geometric_edges(MAX_VEL_1, velocity_bins, 1.4), geometric_edges(MAX_VEL_2, velocity_bins, 1.4))
        self.grid = Grid(edges)
        if kernel == "midpoint":
            self.P = midpoint_kernel(self.grid, step, N_ACTIONS)
        elif kernel == "resampling":
            self.P = resampling_kernel(self.grid, step, N_ACTIONS, int(n_samples), int(kernel_seed))
        else:
            raise ValueError(kernel)
        self.n_states = self.grid.n_cells
        t1, t2, v1, v2 = self.grid.mid.T
        h = -np.cos(t1) - np.cos(t1 + t2)
        x = np.sin(t1) + np.sin(t1 + t2)
        up_left, up_right = (h > 1.0) & (x < -0.3), (h > 1.0) & (x > 0.3)
        rest = (np.abs(t1) < 0.8) & (np.abs(t2) < 1.2) & (np.abs(v1) < 2.0) & (np.abs(v2) < 4.0)
        hanging, horizontal = start_distribution(self.grid, 0.0), start_distribution(self.grid, np.pi / 2)
        none = np.zeros(self.n_states, dtype=bool)
        self.tasks = [
            Task("up_left", "Raise the tip above the line on the left; high on the right fails.", up_left, up_right,
                 hanging),
            Task("up_right", "Raise the tip above the line on the right; high on the left fails.", up_right, up_left,
                 hanging),
            Task("rest", "From rest with link 1 horizontal, come to rest hanging.", rest, none, horizontal),
        ]

    def features(self) -> np.ndarray:
        """The Acrobot-v1 observation at each cell's centre: cos/sin of both angles, velocities scaled to [-1, 1].
        (Scaled bin indices would jump from one end to the other at the upright position, where the goals are.)"""
        t1, t2, v1, v2 = self.grid.mid.T
        return np.stack([np.cos(t1), np.sin(t1), np.cos(t2), np.sin(t2), v1 / MAX_VEL_1, v2 / MAX_VEL_2],
                        1).astype(np.float32)

    def env(self, k: int, failure_discount: float | None = None) -> TaskEnv:
        return TaskEnv(self.P, self.tasks[k], N_ACTIONS, HORIZON, failure_discount)

    def model(self, k: int) -> TaskModel:
        return TaskModel(self.P, self.tasks[k], N_ACTIONS, HORIZON)


if __name__ == "__main__":
    import time

    t0 = time.time()
    seq = AcrobotSequence()
    print(f"kernel {seq.P.shape}, nnz {seq.P.nnz}, built in {time.time() - t0:.0f} s")
    M, G = transfer_matrix(seq.P, seq.tasks, N_ACTIONS, HORIZON, neutral=NEUTRAL_ACTION)
    for k, t in enumerate(seq.tasks):
        print(f"{t.name:10s}", "  ".join(f"{M[k, j]:7.1f} / {G[k, j]:.3f}" for j in range(len(seq.tasks))))
