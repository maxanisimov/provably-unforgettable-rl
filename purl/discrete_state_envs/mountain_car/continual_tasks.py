"""Three-task continual sequences on the bin-resampling MountainCar.

``FORGETTING_SEQUENCE`` makes unconstrained fine-tuning forget every earlier task:

    1. right_flag             reach the flag on the right hill (the original task)
    2. left_hill              reach the top of the left hill instead (x <= -1.0)
    3. valley_park            start at rest on the right hill (x in [0.2, 0.4]) and
                              stop on the valley floor (bins 10-13, |v| < 7.4e-4)

Tasks 1 and 2 both need energy pumping (push along the velocity) but finish in
opposite directions; task 3 needs braking (push against the velocity) in the same
valley states. The optimal policy of each task reaches the goal of every earlier
task with probability below 0.08 (task 2 on task 1) or 1e-6 (task 3 on tasks 1
and 2).

``TASK_SEQUENCE`` is the earlier sequence. Its task 3 revisits task 1 under new
physics, so the final policy forgets task 2 only moderately and keeps task 1:

    1. right_flag
    2. left_hill
    3. right_flag_weak_steep  reach the right flag with a 30% weaker engine
                              (F = 0.0007) on a 20% steeper slope (G = 0.003)

Every task keeps the 32 x 32 grid, the bin resampling and the 200-step limit, and
changes the goal set, the physics, the start or several of these, so each has its
own transition kernel and reward. Only valley_park leaves the standard start. Changing the physics alone would not make the
tasks conflict: pushing along the current velocity solves every engine and
slope, and the optimal actions of such variants differ in 2-3% of the
original policy's time in non-goal states, against 49% for the left-hill goal.
Moving the goal does. Consecutive tasks need different actions
in the same states, so the previous task's policy transfers imperfectly and
adapting to the next task without constraints forgets the previous one. The
exact 200-step returns are in README.md and checked by the tests.

Every task has an exact transition matrix: ``exact_transitions.exact_transition_matrix``
reads the task's force, gravity and goal states from the environment.
``optimal_policy``, ``policy_return`` and ``transfer_matrix`` evaluate policies
on it exactly.

``ContinualMountainCarEnv`` subclasses ``DiscreteMountainCarEnv`` without
modifying it; the ``right_flag`` task reproduces the base environment exactly.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Sequence

import numpy as np

try:  # imported as purl.discrete_state_envs.mountain_car.continual_tasks
    from . import discrete_mountain_car as _dmc
    from .exact_transitions import exact_transition_matrix
except ImportError:  # imported from inside this folder, like the tests and example.py
    import discrete_mountain_car as _dmc
    from exact_transitions import exact_transition_matrix


@dataclass(frozen=True)
class MountainCarTask:
    """Physics and goal of one task.

    The goal is every position bin whose midpoint lies in ``[goal_low, goal_high]``,
    as the base environment's default ``goal_convention="midpoint"`` does for the
    right flag.
    """

    name: str
    description: str
    force: float = _dmc.FORCE
    gravity: float = _dmc.GRAVITY
    goal_low: float = _dmc.GOAL_POSITION
    goal_high: float = np.inf
    # The goal also needs the velocity-bin midpoint to satisfy |v| <= goal_speed_max.
    goal_speed_max: float = np.inf
    # Episodes start at rest with x uniform on this range, discretised.
    start_position_range: tuple[float, float] = _dmc.INITIAL_POSITION_RANGE


RIGHT_FLAG = MountainCarTask(
    "right_flag", "Reach the flag on the right hill (the original task)."
)
LEFT_HILL = MountainCarTask(
    "left_hill",
    "Reach the top of the left hill, position bins with midpoint <= -1.0 (bins 0-3).",
    goal_low=-np.inf,
    goal_high=-1.0,
)
RIGHT_FLAG_WEAK_STEEP = MountainCarTask(
    "right_flag_weak_steep",
    "Reach the right flag with a 30% weaker engine on a 20% steeper slope.",
    force=0.0007,
    gravity=0.003,
)
VALLEY_PARK = MountainCarTask(
    "valley_park",
    "Start at rest on the right hill (x in [0.2, 0.4]) and stop on the valley floor:"
    " position bins 10-13 (midpoint in [-0.65, -0.4]) with |v| < 7.4e-4 (velocity bins 14-17).",
    goal_low=-0.65,
    goal_high=-0.4,
    goal_speed_max=0.0008,
    start_position_range=(0.2, 0.4),
)
TASK_SEQUENCE = (RIGHT_FLAG, LEFT_HILL, RIGHT_FLAG_WEAK_STEEP)
# Every task's optimal policy fails every earlier task; see README.md.
FORGETTING_SEQUENCE = (RIGHT_FLAG, LEFT_HILL, VALLEY_PARK)
TASKS = {task.name: task for task in (*TASK_SEQUENCE, VALLEY_PARK)}


class ContinualMountainCarEnv(_dmc.DiscreteMountainCarEnv):
    """``DiscreteMountainCarEnv`` with the physics and goal of a ``MountainCarTask``.

    ``task`` is a ``MountainCarTask`` or the name of one in ``TASKS``. All other
    keyword arguments go to ``DiscreteMountainCarEnv``, except ``goal_convention``,
    which the task replaces.
    """

    def __init__(self, task: MountainCarTask | str = RIGHT_FLAG, **kwargs: Any) -> None:
        if "goal_convention" in kwargs:
            raise ValueError("The task defines the goal; do not pass goal_convention.")
        self.task = TASKS[task] if isinstance(task, str) else task
        super().__init__(**kwargs)
        self.force = float(self.task.force)
        self.gravity = float(self.task.gravity)
        x_mid = (self.position_edges[:-1] + self.position_edges[1:]) / 2
        v_mid = (self.velocity_edges[:-1] + self.velocity_edges[1:]) / 2
        goal_x = (x_mid >= self.task.goal_low) & (x_mid <= self.task.goal_high)
        goal_v = np.abs(v_mid) <= self.task.goal_speed_max
        self.goal_states = (goal_x[:, None] & goal_v[None, :]).ravel()
        if not self.goal_states.any() or self.goal_states.all():
            raise ValueError("The task's goal must contain some, but not all, states.")
        self.goal_states.setflags(write=False)
        self.goal_convention = f"task:{self.task.name}"
        low, high = self.task.start_position_range
        if not _dmc.MIN_POSITION <= low < high <= _dmc.MAX_POSITION:
            raise ValueError("start_position_range must be an interval inside [-1.2, 0.6].")

    def reset(
        self, *, seed: int | None = None, options: dict | None = None
    ) -> tuple[int, dict[str, Any]]:
        """Start at rest with x uniform on the task's start range, discretised.

        ``options={"state": state_id}`` starts from a given discrete state instead.
        Tasks with the standard start reproduce the base environment exactly.
        """
        options = options or {}
        if "state" in options or self.task.start_position_range == _dmc.INITIAL_POSITION_RANGE:
            return super().reset(seed=seed, options=options)
        super().reset(seed=seed, options={**options, "state": 0})
        self._state = self.discretize_state(
            self.np_random.uniform(*self.task.start_position_range), 0.0
        )
        return self._state, self._info(hit_left_wall=False)

    def initial_state_distribution(self) -> np.ndarray:
        """Exact distribution of the discrete start state, shape ``(n_states,)``.

        Position bin ``i`` gets the fraction of the task's start range it covers.
        The velocity bin is the one containing zero.
        """
        low, high = self.task.start_position_range
        overlap = np.clip(self.position_edges[1:], low, high) - np.clip(
            self.position_edges[:-1], low, high
        )
        zero_velocity_bin = self.decode_state(self.discretize_state(low, 0.0))[1]
        mu = np.zeros(self.n_states)
        mu[
            np.arange(self.n_position_bins) * self.n_velocity_bins + zero_velocity_bin
        ] = overlap / (high - low)
        return mu

    def step_physics(self, position: Any, velocity: Any, action: Any) -> tuple[np.ndarray, np.ndarray]:
        """``mountain_car_step`` with this task's engine force and gravity."""
        position = np.asarray(position, dtype=np.float64)
        velocity = np.asarray(velocity, dtype=np.float64)
        action = np.asarray(action)
        velocity = velocity + ((action - 1) * self.force + np.cos(3 * position) * (-self.gravity))
        velocity = np.clip(velocity, -_dmc.MAX_SPEED, _dmc.MAX_SPEED)
        position = np.clip(position + velocity, _dmc.MIN_POSITION, _dmc.MAX_POSITION)
        velocity = np.where((position == _dmc.MIN_POSITION) & (velocity < 0), 0.0, velocity)
        return position, velocity

    def _sample_successor(
        self, state_id: int, action: int, rng: np.random.Generator | None
    ) -> tuple[int, bool]:
        if self.goal_states[state_id]:
            return state_id, False
        position, velocity = self.sample_continuous_state(state_id, rng)
        next_position, next_velocity = self.step_physics(position, velocity, action)
        return (
            self.discretize_state(next_position, next_velocity),
            bool(next_position == _dmc.MIN_POSITION),
        )

    def estimate_transition_matrix(
        self,
        n_samples: int,
        *,
        sparse: bool = False,
        rng: np.random.Generator | None = None,
        max_batch_samples: int = 1_000_000,
    ) -> Any:
        """The base estimator with this task's physics; see the base docstring."""
        if (
            isinstance(n_samples, bool)
            or not isinstance(n_samples, (int, np.integer))
            or n_samples < 1
        ):
            raise ValueError("n_samples must be a positive integer.")
        rng = self.np_random if rng is None else rng
        S, A, n_v = self.n_states, self.n_actions, self.n_velocity_bins
        states_per_batch = max(1, max_batch_samples // (A * n_samples))
        rows, cols, counts = [], [], []
        for start in range(0, S, states_per_batch):
            states = np.arange(start, min(start + states_per_batch, S))
            states = states[~self.goal_states[states]]
            if states.size == 0:
                continue
            state = np.repeat(states, A * n_samples)
            action = np.tile(np.repeat(np.arange(A), n_samples), states.size)
            i, j = np.divmod(state, n_v)
            u = rng.random((state.size, 2))
            x_low, x_high = self.position_edges[i], self.position_edges[i + 1]
            v_low, v_high = self.velocity_edges[j], self.velocity_edges[j + 1]
            position = x_low + (x_high - x_low) * u[:, 0]
            velocity = v_low + (v_high - v_low) * u[:, 1]
            next_state = self.discretize_states(*self.step_physics(position, velocity, action))
            keys, count = np.unique((state * A + action) * S + next_state, return_counts=True)
            rows.append(keys // S)
            cols.append(keys % S)
            counts.append(count)
        goal = np.flatnonzero(self.goal_states)
        rows.append((goal[:, None] * A + np.arange(A)).ravel())
        cols.append(np.repeat(goal, A))
        counts.append(np.full(goal.size * A, n_samples))
        rows, cols = np.concatenate(rows), np.concatenate(cols)
        probabilities = np.concatenate(counts) / n_samples
        if sparse:
            from scipy.sparse import csr_matrix

            return csr_matrix((probabilities, (rows, cols)), shape=(S * A, S))
        P = np.zeros((S * A, S))
        P[rows, cols] = probabilities
        return P.reshape(S, A, S)


def make_task_sequence(
    tasks: Sequence[MountainCarTask | str] = TASK_SEQUENCE, **kwargs: Any
) -> list[ContinualMountainCarEnv]:
    """One environment per task, in order."""
    return [ContinualMountainCarEnv(task, **kwargs) for task in tasks]


# ---------------------------------------------------------------------------
# Exact evaluation on the task kernels
# ---------------------------------------------------------------------------
def reward_table(env: _dmc.DiscreteMountainCarEnv) -> np.ndarray:
    """``R[s, a]``: -1 from non-goal states, 0 from goal states."""
    return np.repeat(np.where(env.goal_states, 0.0, -1.0)[:, None], env.n_actions, axis=1)


def optimal_policy(P: np.ndarray, R: np.ndarray, horizon: int = 200) -> np.ndarray:
    """Time-dependent optimal actions ``pi[t, s]`` for the undiscounted horizon return."""
    V = np.zeros(P.shape[0])
    policy = np.empty((horizon, P.shape[0]), dtype=np.int64)
    for t in reversed(range(horizon)):
        Q = R + P @ V
        policy[t] = Q.argmax(axis=1)
        V = Q.max(axis=1)
    return policy


def policy_return(
    P: np.ndarray, R: np.ndarray, policy: np.ndarray, mu: np.ndarray, horizon: int = 200
) -> float:
    """Exact expected undiscounted return over ``horizon`` steps from start distribution ``mu``.

    ``policy`` is ``pi[t, s]`` (time-dependent) or ``pi[s]`` (stationary).
    """
    policy = np.broadcast_to(policy, (horizon, P.shape[0])) if np.ndim(policy) == 1 else policy
    states = np.arange(P.shape[0])
    V = np.zeros(P.shape[0])
    for t in reversed(range(horizon)):
        action = policy[t]
        V = R[states, action] + P[states, action] @ V
    return float(mu @ V)


def goal_probability(
    P: np.ndarray,
    goal_states: np.ndarray,
    policy: np.ndarray,
    mu: np.ndarray,
    horizon: int = 200,
) -> float:
    """Exact probability of reaching ``goal_states`` within ``horizon`` steps from ``mu``.

    Goal states absorb, so this is the goal mass after ``horizon`` steps.
    ``policy`` is ``pi[t, s]`` (time-dependent) or ``pi[s]`` (stationary).
    """
    policy = np.broadcast_to(policy, (horizon, P.shape[0])) if np.ndim(policy) == 1 else policy
    states = np.arange(P.shape[0])
    d = np.asarray(mu, dtype=np.float64)
    for t in range(horizon):
        d = d @ P[states, policy[t]]
    return float(d[goal_states].sum())


def transfer_matrix(
    envs: Sequence[_dmc.DiscreteMountainCarEnv],
    horizon: int = 200,
    *,
    return_goal_probability: bool = False,
) -> np.ndarray | tuple[np.ndarray, np.ndarray]:
    """``M[k, j]``: exact return on task k of the policy optimal for task j.

    With ``return_goal_probability=True`` also returns ``G[k, j]``, that policy's
    exact probability of reaching task k's goal within ``horizon`` steps.
    """
    kernels = [(exact_transition_matrix(env), reward_table(env)) for env in envs]
    policies = [optimal_policy(P, R, horizon) for P, R in kernels]
    M = np.array(
        [
            [
                policy_return(P, R, policy, env.initial_state_distribution(), horizon)
                for policy in policies
            ]
            for env, (P, R) in zip(envs, kernels)
        ]
    )
    if not return_goal_probability:
        return M
    G = np.array(
        [
            [
                goal_probability(P, env.goal_states, policy, env.initial_state_distribution(), horizon)
                for policy in policies
            ]
            for env, (P, _) in zip(envs, kernels)
        ]
    )
    return M, G
