"""Gymnasium environment stepping a task's exact kernel, with a transition log for the confidence sets."""

from __future__ import annotations

import gymnasium as gym
import numpy as np


class TabularTaskEnv(gym.Env):
    """Episodes of ``horizon`` steps from the start distribution; next states drawn from P[s, a], reward r[s, a, s'].

    ``shaped=True`` adds the task's potential-based shaping to the reward (training only; see ``tasks``).
    ``log=True`` records every transition (s, a, s') and every start state, the data behind a task's confidence set:
    ``transition_counts`` returns them as counts over the model's states (the virtual start s0 = S holds the reset
    samples, one per action row, since every action from s0 leads to the same start distribution)."""

    metadata = {"render_modes": []}

    def __init__(self, task, log: bool = False, shaped: bool = False):
        self.task = task
        self.potential = task.potential if shaped else None
        if shaped and task.potential is None:
            raise ValueError(f"{task.name} has no shaping potential.")
        self.cdf = np.cumsum(task.P, -1)
        self.mu_cdf = np.cumsum(task.mu)
        self.r3 = task.r3
        self.obs_table = task.obs
        self.horizon = int(task.horizon)
        self.n_states = int(task.n_states)
        self.observation_space = gym.spaces.Box(-np.inf, np.inf, (self.obs_table.shape[1],), dtype=np.float32)
        self.action_space = gym.spaces.Discrete(int(task.n_actions))
        self.rng = np.random.default_rng(0)
        self.s = 0
        self.t = 0
        self.logging = bool(log)
        self._log = np.zeros((0, 3), dtype=np.int32)
        self._log_n = 0
        self._starts: list[int] = []

    def _append(self, s: int, a: int, s2: int) -> None:
        if self._log_n == len(self._log):
            grown = np.zeros((max(65_536, 2 * len(self._log)), 3), dtype=np.int32)
            grown[:self._log_n] = self._log
            self._log = grown
        self._log[self._log_n] = (s, a, s2)
        self._log_n += 1

    def reset(self, *, seed: int | None = None, options: dict | None = None):
        super().reset(seed=seed)
        if seed is not None:
            self.rng = np.random.default_rng(seed)
            self.action_space.seed(int(seed))
        self.s = int(min(np.searchsorted(self.mu_cdf, self.rng.random(), side="right"), self.n_states - 1))
        self.t = 0
        if self.logging:
            self._starts.append(self.s)
        return self.obs_table[self.s].copy(), {"safe": True}

    def step(self, action):
        a = int(action)
        s = self.s
        s2 = int(min(np.searchsorted(self.cdf[s, a], self.rng.random(), side="right"), self.n_states - 1))
        reward = float(self.r3[s, a, s2])
        if self.potential is not None:
            reward += float(self.task.action_shift[a] + self.potential[s2] - self.potential[s])
        self.t += 1
        if self.logging:
            self._append(s, a, s2)
        self.s = s2
        return self.obs_table[s2].copy(), reward, False, self.t >= self.horizon, {"safe": True}

    def transition_counts(self) -> dict:
        """Counts over the model's S + 1 states: n[s, a, s'], summed rewards and squared rewards, episode starts."""
        S, A = self.n_states, int(self.action_space.n)
        log = self._log[:self._log_n]
        n = np.zeros((S + 1, A, S + 1))
        r_sum = np.zeros_like(n)
        r_sq = np.zeros_like(n)
        np.add.at(n, (log[:, 0], log[:, 1], log[:, 2]), 1.0)
        rewards = self.r3[log[:, 0], log[:, 1], log[:, 2]]
        np.add.at(r_sum, (log[:, 0], log[:, 1], log[:, 2]), rewards)
        np.add.at(r_sq, (log[:, 0], log[:, 1], log[:, 2]), rewards ** 2)
        starts = np.bincount(np.asarray(self._starts, dtype=np.int64), minlength=S).astype(np.float64)
        n[S, :, :S] = starts[None, :]
        return {"n": n, "r_sum": r_sum, "r_sq": r_sq, "transitions": int(len(log)), "episodes": int(len(self._starts)),
                "start": S}
