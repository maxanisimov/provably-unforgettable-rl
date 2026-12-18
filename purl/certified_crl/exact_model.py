"""Exact (known) finite-horizon task models with sparse kernels, for the retention certificates.

``ExactTaskModel`` holds a task's kernel as a torch sparse CSR matrix [S * A, S], its per-state reward, terminal
(goal) mask, start distribution and horizon, and computes the robust value over allowed action sets
(``robust_greedy_value``), a policy's exact return and the states reachable under allowed actions.
``retention_target`` is the guarantee worst + rho (J - worst); ``kappa_action_sets`` the kappa-optimal action sets
the box must keep. All values are undiscounted."""

from __future__ import annotations

import math

import numpy as np
import torch


class ExactTaskModel:
    """Exact kernel, cost, goal and start distribution of one task, as float64 torch tensors.

    Built from explicit arrays (``P_rows`` [S * A, S] with row s * A + a, the terminal mask, the start
    distribution ``mu`` and the number of actions) or from any ``finite_mdp.TaskModel``-like object
    (``ExactTaskModel.from_task_model``). Goal states are terminal (value 0); by default every other state,
    including an absorbing failure sink, costs -1 per step (``reward`` overrides it per state)."""

    def __init__(self, horizon: int, *, P_rows, terminal, mu, n_actions, reward=None, worst_return=None) -> None:
        import scipy.sparse as scipy_sparse

        P_rows = scipy_sparse.csr_matrix(P_rows)
        self.n_states, self.n_actions = P_rows.shape[1], int(n_actions)
        self.horizon = int(horizon)
        coo = P_rows.tocoo()
        self.P = torch.sparse_coo_tensor(np.vstack([coo.row, coo.col]), coo.data,
                                         size=P_rows.shape).coalesce().to_sparse_csr()  # row s * A + a
        self._support = [(P_rows[a::self.n_actions] > 0).tocsr() for a in range(self.n_actions)]
        self.terminal = torch.tensor(np.asarray(terminal, dtype=bool))
        state_reward = (torch.where(self.terminal, 0.0, -1.0).double() if reward is None
                        else torch.tensor(np.asarray(reward, dtype=np.float64)))
        self.reward = state_reward[:, None].expand(-1, self.n_actions)
        self.worst_return = -float(horizon) if worst_return is None else float(worst_return)
        self.mu = torch.tensor(np.asarray(mu, dtype=np.float64))
        self.live = (~self.terminal).nonzero()[:, 0]

    @classmethod
    def from_task_model(cls, task_model) -> "ExactTaskModel":
        """From a finite_mdp.TaskModel (its kernel is already absorbing in goal and failure states)."""
        return cls(task_model.H, P_rows=task_model.P, terminal=task_model.task.goal,
                   mu=task_model.task.start, n_actions=task_model.A, reward=task_model.r,
                   worst_return=task_model.worst_return)

    def backup(self, V: torch.Tensor) -> torch.Tensor:
        """Q[s, a] = r(s, a) + E[V(S') | s, a]."""
        return self.reward + (self.P @ V).reshape(self.n_states, self.n_actions)

    def robust_greedy_value(self, allowed_live: torch.Tensor) -> float:
        """mu . L_0: the worst expected return over every policy choosing allowed actions [N_live, A] (certificate)."""
        allowed = torch.ones(self.n_states, self.n_actions, dtype=torch.bool)
        allowed[self.live] = allowed_live
        L = torch.zeros(self.n_states, dtype=torch.float64)
        for _ in range(self.horizon):
            L = torch.where(self.terminal, 0.0, torch.where(allowed, self.backup(L), math.inf).min(-1).values)
        return float(self.mu @ L)

    def policy_return(self, probs_live: torch.Tensor) -> float:
        """Exact expected return of the stationary policy probs_live [N_live, A]."""
        probs = torch.zeros(self.n_states, self.n_actions, dtype=torch.float64)
        probs[self.live] = probs_live.double()
        V = torch.zeros(self.n_states, dtype=torch.float64)
        for _ in range(self.horizon):
            V = torch.where(self.terminal, 0.0, (probs * self.backup(V)).sum(-1))
        return float(self.mu @ V)

    def source_q_values(self, greedy_live: torch.Tensor) -> torch.Tensor:
        """Q_0[s, a] on the live states: take a now, then follow the greedy source policy for the rest of the horizon."""
        policy = torch.zeros(self.n_states, dtype=torch.long)
        policy[self.live] = greedy_live
        V = torch.zeros(self.n_states, dtype=torch.float64)
        for _ in range(self.horizon - 1):
            V = torch.where(self.terminal, 0.0, self.backup(V).gather(-1, policy[:, None]).squeeze(-1))
        return self.backup(V)[self.live]

    def reachable(self, allowed_live: torch.Tensor) -> torch.Tensor:
        """[N_live]: live states reachable from the start within the horizon by policies choosing allowed actions."""
        allowed = np.zeros((self.n_states, self.n_actions), dtype=bool)
        allowed[self.live.numpy()] = allowed_live.numpy()
        terminal = self.terminal.numpy()
        reach = self.mu.numpy() > 0
        for _ in range(self.horizon):
            new = reach.copy()
            for a in range(self.n_actions):
                rows = np.flatnonzero(reach & ~terminal & allowed[:, a])
                if rows.size:
                    new[self._support[a][rows].indices] = True
            if np.array_equal(new, reach):
                break
            reach = new
        return torch.tensor(reach)[self.live]

def retention_target(own_return: float, retain_fraction: float, horizon: int, worst: float | None = None) -> float:
    """Guaranteed return: a fraction of the improvement over the worst return, worst + rho (J - worst); the worst
    return defaults to -H (cost -1 per step), giving -H + rho (J + H), the steps saved against the time limit.

    Capped at the policy's own return: at rho = 1, worst + (J - worst) can round one ulp above J, and no box (not
    even the point theta) can then reach it. For rho < 1 the cap never binds."""
    worst = -horizon if worst is None else worst
    return min(worst + float(retain_fraction) * (own_return - worst), own_return)

def kappa_action_sets(model: ExactTaskModel, greedy_live: torch.Tensor, target: float, iters: int = 50):
    """Largest kappa whose kappa-optimal sets (Q_0 within kappa of the greedy action) keep a robust value >= target."""
    Q0 = model.source_q_values(greedy_live)
    best = Q0.gather(-1, greedy_live[:, None])
    own = torch.nn.functional.one_hot(greedy_live, model.n_actions).bool()
    if model.robust_greedy_value(own) < target - 1e-9:
        raise RuntimeError("The policy itself does not meet the target.")

    def sets(kappa: float) -> torch.Tensor:
        return (Q0 >= best - kappa) | own

    if model.robust_greedy_value(sets(0.0)) < target:
        return own, 0.0
    lo, hi = 0.0, float(Q0.max() - Q0.min()) + 1e-9
    for _ in range(iters):
        mid = 0.5 * (lo + hi)
        lo, hi = (mid, hi) if model.robust_greedy_value(sets(mid)) >= target else (lo, mid)
    return sets(lo), lo
