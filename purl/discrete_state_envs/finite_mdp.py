"""Finite MDPs built from continuous dynamics on a rectangular grid, and goal-reaching tasks on them.

A ``Grid`` cuts a box of the continuous state space into cells. A transition kernel P[s, a, s'] is built once from
the continuous dynamics, in one of two ways:

- ``resampling_kernel``: the bin-resampling construction of Voloshin et al. (NeurIPS 2022, App. E.1), as in
  ``mountain_car/discrete_mountain_car.py``. From cell s the continuous state is drawn uniformly in the cell, one step
  of the dynamics is taken and the result is binned. The kernel is estimated with ``n_samples`` draws per (cell,
  action) and then fixed: the finite MDP is *defined* by the estimated table, so it is its exact model.
- ``midpoint_kernel``: the deterministic construction: the next cell is the cell of one dynamics step from the cell's
  centre.

An optional failure test sends a successor to an absorbing failure sink (index ``n_cells``).

A ``Task`` is a goal-reaching task on such a kernel, in the form of the MountainCar continual tasks: cost -1 per step
outside the goal, goal cells absorbing at zero cost (the episode ends there), failure cells absorbing at cost
``fail_cost`` per step until the time limit, and a start distribution over cells. ``TaskEnv`` is its Gymnasium environment: it samples
successors from the kernel table, so every evaluation on the table is exact for it.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from typing import Any, Callable, Sequence

import gymnasium as gym
import numpy as np
import scipy.sparse as sp


def geometric_edges(limit: float, n_bins: int, ratio: float) -> np.ndarray:
    """Symmetric edges on [-limit, limit] with zero as an edge and widths growing by `ratio` away from zero."""
    if n_bins % 2:
        raise ValueError("n_bins must be even.")
    k = np.arange(n_bins // 2 + 1)
    half = limit * (ratio**k - 1) / (ratio ** (n_bins // 2) - 1)
    return np.concatenate([-half[::-1], half[1:]])


class Grid:
    """A rectangular grid of cells over a box; cell id = ravel_multi_index(bin indices)."""

    def __init__(self, edges: Sequence[np.ndarray]) -> None:
        self.edges = [np.asarray(e, dtype=np.float64) for e in edges]
        self.shape = tuple(len(e) - 1 for e in self.edges)
        self.n_cells = int(np.prod(self.shape))
        self.dims = len(self.edges)
        self.index = np.array(np.unravel_index(np.arange(self.n_cells), self.shape)).T  # (n_cells, dims)
        self.mid = np.stack([0.5 * (e[1:] + e[:-1])[self.index[:, d]] for d, e in enumerate(self.edges)], 1)

    def cells_of(self, states: np.ndarray) -> np.ndarray:
        """Cell ids of continuous states (n, dims); values outside the box go to the end bins."""
        bins = [np.clip(np.searchsorted(e, states[:, d], side="right") - 1, 0, len(e) - 2)
                for d, e in enumerate(self.edges)]
        return np.ravel_multi_index(bins, self.shape)

    def uniform_in(self, cells: np.ndarray, rng: np.random.Generator) -> np.ndarray:
        idx = self.index[cells]
        low = np.stack([e[idx[:, d]] for d, e in enumerate(self.edges)], 1)
        high = np.stack([e[idx[:, d] + 1] for d, e in enumerate(self.edges)], 1)
        return low + (high - low) * rng.random(low.shape)

    def features(self) -> np.ndarray:
        """Bin indices scaled to [0, 1], one column per dimension (the actor's input)."""
        return (self.index / (np.array(self.shape) - 1)).astype(np.float32)


StepFn = Callable[[np.ndarray, np.ndarray], np.ndarray]
FailFn = Callable[[np.ndarray], np.ndarray]


def _assemble(n_rows: int, n_cols: int, rows, cols, vals) -> sp.csr_matrix:
    P = sp.csr_matrix((np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))), shape=(n_rows, n_cols))
    P.sum_duplicates()
    P.sort_indices()
    return P


def resampling_kernel(grid: Grid, step: StepFn, n_actions: int, n_samples: int, seed: int,
                      fails: FailFn | None = None, chunk: int = 2000) -> sp.csr_matrix:
    """Bin-resampling kernel, rows s * A + a, estimated with n_samples uniform draws per (cell, action)."""
    rng = np.random.default_rng(seed)
    n = grid.n_cells + (fails is not None)
    rows, cols, vals = [], [], []
    for a in range(n_actions):
        for start in range(0, grid.n_cells, chunk):
            cells = np.arange(start, min(grid.n_cells, start + chunk))
            src = np.repeat(cells, n_samples)
            nxt_state = step(grid.uniform_in(src, rng), np.full(src.size, a))
            nxt = grid.cells_of(nxt_state)
            if fails is not None:
                nxt = np.where(fails(nxt_state), grid.n_cells, nxt)
            key, count = np.unique((src * n_actions + a) * n + nxt, return_counts=True)
            rows.append(key // n)
            cols.append(key % n)
            vals.append(count / n_samples)
    if fails is not None:  # the failure sink is absorbing
        rows.append(grid.n_cells * n_actions + np.arange(n_actions))
        cols.append(np.full(n_actions, grid.n_cells))
        vals.append(np.ones(n_actions))
    return _assemble(n * n_actions, n, rows, cols, vals)


def midpoint_kernel(grid: Grid, step: StepFn, n_actions: int, fails: FailFn | None = None) -> sp.csr_matrix:
    """Deterministic kernel: the cell of one step of the dynamics from the cell's centre."""
    n = grid.n_cells + (fails is not None)
    rows, cols, vals = [], [], []
    for a in range(n_actions):
        nxt_state = step(grid.mid.copy(), np.full(grid.n_cells, a))
        nxt = grid.cells_of(nxt_state)
        if fails is not None:
            nxt = np.where(fails(nxt_state), grid.n_cells, nxt)
        rows.append(np.arange(grid.n_cells) * n_actions + a)
        cols.append(nxt)
        vals.append(np.ones(grid.n_cells))
    if fails is not None:
        rows.append(grid.n_cells * n_actions + np.arange(n_actions))
        cols.append(np.full(n_actions, grid.n_cells))
        vals.append(np.ones(n_actions))
    return _assemble(n * n_actions, n, rows, cols, vals)


def kernel_digest(P: sp.csr_matrix) -> str:
    h = hashlib.sha256()
    for array in (P.indptr, P.indices, P.data):
        h.update(np.ascontiguousarray(array).tobytes())
    return h.hexdigest()


@dataclass
class Task:
    """A goal-reaching task: masks over all states of the kernel (cells and the failure sink, if any)."""

    name: str
    description: str
    goal: np.ndarray
    fail: np.ndarray
    start: np.ndarray  # distribution over states
    fail_cost: float = 1.0  # cost per step in a failure state (1 = the same as not having reached the goal)

    def reward(self) -> np.ndarray:
        """r[s]: 0 in goal states, -fail_cost in failure states, -1 elsewhere."""
        return np.where(self.goal, 0.0, np.where(self.fail, -float(self.fail_cost), -1.0))

    def __post_init__(self) -> None:
        if (self.goal & self.fail).any():
            raise ValueError("A state cannot be both goal and failure.")
        if not np.isclose(self.start.sum(), 1.0) or (self.start[self.goal | self.fail] > 0).any():
            raise ValueError("The start distribution must sum to 1 and avoid goal and failure states.")


def absorbing_kernel(P: sp.csr_matrix, absorbing: np.ndarray, n_actions: int) -> sp.csr_matrix:
    """P with every row of an absorbing state replaced by a self-loop."""
    rows_absorbing = np.repeat(absorbing, n_actions)
    keep = sp.diags((~rows_absorbing).astype(np.float64)) @ P
    loops = sp.csr_matrix((np.ones(int(rows_absorbing.sum())),
                           (np.flatnonzero(rows_absorbing), np.repeat(np.flatnonzero(absorbing), n_actions))),
                          shape=P.shape)
    out = (keep + loops).tocsr()
    out.eliminate_zeros()
    out.sort_indices()
    return out


class TaskModel:
    """Exact model of a task: absorbing kernel, cost, goal, start; exact evaluation of stationary policies."""

    def __init__(self, P: sp.csr_matrix, task: Task, n_actions: int, horizon: int) -> None:
        self.task, self.A, self.H = task, int(n_actions), int(horizon)
        self.P = absorbing_kernel(P, task.goal | task.fail, n_actions)
        self.S = self.P.shape[1]
        self.P_actions = [self.P[a::n_actions].tocsr() for a in range(n_actions)]
        self.r = task.reward()
        self.worst_return = -self.H * max(1.0, float(task.fail_cost))  # failing at once

    def evaluate(self, probs: np.ndarray) -> tuple[float, float]:
        """Exact expected H-step return and goal probability of the stationary policy probs[s, a]."""
        P_pi = sum(sp.diags(probs[:, a]) @ P_a for a, P_a in enumerate(self.P_actions)).tocsr()
        V = np.zeros(self.S)
        d = self.task.start.copy()
        P_pi_T = P_pi.T.tocsr()
        for _ in range(self.H):
            V = self.r + P_pi @ V
            V[self.task.goal] = 0.0
            d = P_pi_T @ d
        return float(self.task.start @ V), float(d[self.task.goal].sum())

    def optimal_policy(self, neutral: int | None = None) -> np.ndarray:
        """Time-dependent optimal actions pi[t, s]; ties in goal states broken towards `neutral` if given."""
        R = np.repeat(self.r[:, None], self.A, 1)
        V = np.zeros(self.S)
        policy = np.zeros((self.H, self.S), dtype=np.int64)
        for t in reversed(range(self.H)):
            Q = R + (self.P @ V).reshape(self.S, self.A)
            policy[t] = Q.argmax(1)
            V = Q.max(1)
            V[self.task.goal] = 0.0
            if neutral is not None:
                policy[t][self.task.goal] = neutral
        return policy

    def policy_value(self, policy: np.ndarray) -> tuple[float, float]:
        """Exact return and goal probability of a time-dependent deterministic policy pi[t, s]."""
        s = np.arange(self.S)
        V = np.zeros(self.S)
        for t in reversed(range(self.H)):
            V = self.r + self.P[s * self.A + policy[t]] @ V
            V[self.task.goal] = 0.0
        d = self.task.start.copy()
        for t in range(self.H):
            d = self.P[s * self.A + policy[t]].T @ d
        return float(self.task.start @ V), float(d[self.task.goal].sum())


def transfer_matrix(P: sp.csr_matrix, tasks: Sequence[Task], n_actions: int, horizon: int,
                    neutral: int | None = None) -> tuple[np.ndarray, np.ndarray]:
    """M[k, j], G[k, j]: exact return and goal probability on task k of the optimal policy of task j."""
    models = [TaskModel(P, t, n_actions, horizon) for t in tasks]
    policies = [m.optimal_policy(neutral) for m in models]
    M = np.zeros((len(tasks), len(tasks)))
    G = np.zeros_like(M)
    for k, m in enumerate(models):
        for j, pi in enumerate(policies):
            M[k, j], G[k, j] = m.policy_value(pi)
    return M, G


class TaskEnv(gym.Env):
    """Gymnasium environment of a task: discrete states, successors sampled from the kernel table."""

    metadata = {"render_modes": []}

    def __init__(self, P: sp.csr_matrix, task: Task, n_actions: int, horizon: int,
                 failure_discount: float | None = None) -> None:
        """With ``failure_discount`` = gamma, entering a failure state ends the episode with the one-off reward
        -1 - gamma * fail_cost / (1 - gamma): the discounted value of staying in the absorbing failure state for ever.
        A learner with discount gamma that bootstraps at the time limit then gets the same targets as with the
        absorbing state, without filling its replay with self-transitions of the sink. The task (and its exact
        evaluation) is unchanged."""
        super().__init__()
        self.task, self.A, self.H = task, int(n_actions), int(horizon)
        self.failure_discount = failure_discount
        self.P = P
        self.n_states = P.shape[1]
        self._reward = task.reward()
        self.observation_space = gym.spaces.Discrete(self.n_states)
        self.action_space = gym.spaces.Discrete(self.A)
        self._state: int | None = None
        self._t = 0

    def _sample_next(self, state: int, action: int) -> int:
        if self.task.goal[state] or self.task.fail[state]:
            return state
        row = state * self.A + action
        lo, hi = self.P.indptr[row], self.P.indptr[row + 1]
        u = self.np_random.random()
        k = int(np.searchsorted(np.cumsum(self.P.data[lo:hi]), u, side="right"))
        return int(self.P.indices[lo + min(k, hi - lo - 1)])

    def reset(self, *, seed: int | None = None, options: dict | None = None) -> tuple[int, dict]:
        super().reset(seed=seed)
        self._state = int(self.np_random.choice(self.n_states, p=self.task.start))
        self._t = 0
        return self._state, {}

    def step(self, action: Any) -> tuple[int, float, bool, bool, dict]:
        assert self._state is not None, "Call reset() before step()."
        reward = float(self._reward[self._state])
        self._state = self._sample_next(self._state, int(action))
        self._t += 1
        terminated = bool(self.task.goal[self._state])
        failed = bool(self.task.fail[self._state])
        if failed and self.failure_discount is not None:
            g = float(self.failure_discount)
            reward -= g * float(self.task.fail_cost) / (1.0 - g)
            terminated = True
        truncated = self._t >= self.H
        info = {"is_success": bool(self.task.goal[self._state]), "failed": failed}
        return self._state, reward, terminated, truncated, info
