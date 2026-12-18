"""Continuous-state Gymnasium environments for the MountainCar task sequences.

``ContinuousMountainCarTask`` wraps Gymnasium's ``MountainCarEnv`` and runs one
``MountainCarTask`` from ``continual_tasks`` on the original continuous state space:

* physics: Gymnasium's own ``MountainCarEnv.step`` with the task's engine force and gravity
  (the base values for ``left_hill``), so states and observations are bit-identical to
  ``MountainCar-v0`` under the same actions;
* start: Gymnasium's reset, at rest with x uniform on the task's start range
  (``[-0.6, -0.4]`` for ``left_hill``, through the same random draws as ``MountainCar-v0``);
* termination: the task's goal predicate on the continuous state after the step,
  ``goal_low <= x <= goal_high and |v| <= goal_speed_max``. For ``left_hill`` this is
  ``x <= -1.0`` at any velocity; the right flag (``x >= 0.5, v >= 0``) no longer ends the episode;
* reward: -1 per step, including the terminating step, as in ``MountainCar-v0``;
* ``info["is_success"]`` is ``True`` on the terminating step (SB3 logs it as ``success_rate``);
* observation: by default (``task_id=True``) the float32 ``(x, v)`` of ``MountainCar-v0`` followed
  by a one-hot task ID, the task's position in ``FORGETTING_SEQUENCE`` (right_flag, left_hill,
  valley_park), as ``--task-input onehot`` in ``run_voloshin_mountaincar_continual_rl.py``.
  ``task_id=False`` gives the plain 2-dimensional observation of ``MountainCar-v0``.

Without the right-flag termination, a car that passes the hilltop (x = pi/6 ~ 0.52) is pulled
to the right edge x = 0.6, where position is clipped but velocity is not reset. Pushing left
there decelerates by only ~4.3e-4 per step, so leaving the edge at full speed takes ~160 steps.

The goal is the continuous predicate, not the union of the discrete goal cells
(``ContinualMountainCarEnv`` uses bin midpoints, which for ``left_hill`` covers bins 0-3,
i.e. x < -0.975). It is the same predicate as ``MountainCarCont`` in
``purl/experiments/continuous_transfer_eval.py``.

The three tasks of ``FORGETTING_SEQUENCE`` are registered with Gymnasium's 200-step limit:

* ``MountainCarRightFlag-v0`` (task 1): start x0 ~ U[-0.6, -0.4] at rest; goal x >= 0.5;
* ``MountainCarLeftHill-v0`` (task 2): same start; goal x <= -1.0;
* ``MountainCarValleyPark-v0`` (task 3): start at rest on the right hill, x0 ~ U[0.2, 0.4];
  goal: stopped on the valley floor, x in [-0.65, -0.4] and |v| <= 8e-4.

    import gymnasium as gym
    from purl.discrete_state_envs.mountain_car import continuous_tasks  # registers the ids
    env = gym.make("MountainCarLeftHill-v0")                  # obs = (x, v, 0, 1, 0)
    env = gym.make("MountainCarValleyPark-v0")                # obs = (x, v, 0, 0, 1)
    env = gym.make("MountainCarLeftHill-v0", task_id=False)   # obs = (x, v)

``task_goal(task, x, v)`` is the goal predicate, vectorised; the wrapper and the vectorised
rollouts in ``purl/bellman_certificate/policy_gradient.py`` both use it.

``make_continuous_task(task, max_episode_steps=None)`` gives the untruncated version.
"""

from __future__ import annotations

from typing import Any

import gymnasium as gym
import numpy as np
from gymnasium.envs.classic_control.mountain_car import MountainCarEnv
from gymnasium.wrappers import TimeLimit

try:  # imported as purl.discrete_state_envs.mountain_car.continuous_tasks
    from .continual_tasks import (
        FORGETTING_SEQUENCE,
        LEFT_HILL,
        TASK_SEQUENCE,
        VALLEY_PARK,
        MountainCarTask,
    )
except ImportError:  # imported from inside this folder, like the tests
    from continual_tasks import (
        FORGETTING_SEQUENCE,
        LEFT_HILL,
        TASK_SEQUENCE,
        VALLEY_PARK,
        MountainCarTask,
    )

TASKS = {t.name: t for t in TASK_SEQUENCE + FORGETTING_SEQUENCE}
ID_SEQUENCE = FORGETTING_SEQUENCE  # the one-hot task ID is the position in this sequence
RIGHT_FLAG_ID = "MountainCarRightFlag-v0"
LEFT_HILL_ID = "MountainCarLeftHill-v0"
VALLEY_PARK_ID = "MountainCarValleyPark-v0"
DEFAULT_START = (-0.6, -0.4)  # MountainCarEnv.reset default


def task_goal(task: MountainCarTask | str, x, v):
    """The task's goal predicate on continuous states (vectorised; scalars give a 0-d array):
    goal_low <= x <= goal_high and |v| <= goal_speed_max."""
    t = TASKS[task] if isinstance(task, str) else task
    x = np.asarray(x)
    v = np.asarray(v)
    return (x >= t.goal_low) & (x <= t.goal_high) & (np.abs(v) <= t.goal_speed_max)


class ContinuousMountainCarTask(gym.Wrapper):
    """One task of the MountainCar sequences on the continuous state space."""

    def __init__(self, env: gym.Env, task: MountainCarTask | str = LEFT_HILL,
                 task_id: bool = True, sequence=ID_SEQUENCE) -> None:
        super().__init__(env)
        self.task = TASKS[task] if isinstance(task, str) else task
        self.task_id = task_id
        self.n_tasks = len(sequence)
        self.task_index = None
        if task_id:
            names = [t.name for t in sequence]
            if self.task.name not in names:
                raise ValueError(f"task {self.task.name!r} is not in the task-ID sequence {names}")
            self.task_index = names.index(self.task.name)
            self.one_hot = np.zeros(self.n_tasks, dtype=np.float32)
            self.one_hot[self.task_index] = 1.0
            box = env.observation_space
            self.observation_space = gym.spaces.Box(
                np.concatenate([box.low, np.zeros(self.n_tasks, np.float32)]),
                np.concatenate([box.high, np.ones(self.n_tasks, np.float32)]), dtype=np.float32)
        base = env.unwrapped
        if not isinstance(base, MountainCarEnv):
            raise TypeError("ContinuousMountainCarTask wraps gymnasium's MountainCarEnv.")
        base.force = self.task.force
        base.gravity = self.task.gravity
        # MountainCarEnv only uses goal_position for its own termination test, which this
        # wrapper replaces, and to draw the flag; move the flag to the edge of the goal.
        base.goal_position = (self.task.goal_low if np.isfinite(self.task.goal_low)
                              else self.task.goal_high)

    def goal(self, position: float, velocity: float) -> bool:
        return bool(task_goal(self.task, position, velocity))

    def observation(self, obs):
        return np.concatenate([obs, self.one_hot]) if self.task_id else obs

    def reset(self, *, seed: int | None = None, options: dict[str, Any] | None = None):
        options = dict(options or {})
        low, high = self.task.start_position_range
        if (low, high) != DEFAULT_START:
            options.setdefault("low", low)
            options.setdefault("high", high)
        obs, info = self.env.reset(seed=seed, options=options or None)
        return self.observation(obs), info

    def step(self, action):
        obs, reward, _, truncated, info = self.env.step(action)
        position, velocity = self.env.unwrapped.state
        terminated = self.goal(float(position), float(velocity))
        info = dict(info)
        info["is_success"] = terminated
        return self.observation(obs), reward, terminated, truncated, info


def make_continuous_task(task: MountainCarTask | str = LEFT_HILL,
                         max_episode_steps: int | None = 200,
                         render_mode: str | None = None, task_id: bool = True,
                         sequence=ID_SEQUENCE) -> gym.Env:
    """The wrapped environment, with a ``TimeLimit`` unless ``max_episode_steps`` is None."""
    env: gym.Env = ContinuousMountainCarTask(MountainCarEnv(render_mode=render_mode), task,
                                             task_id=task_id, sequence=sequence)
    if max_episode_steps is not None:
        env = TimeLimit(env, max_episode_steps)
    return env


def _registered_entry_point(task: str = LEFT_HILL.name, render_mode: str | None = None,
                            task_id: bool = True):
    # gym.make adds the TimeLimit from the registration's max_episode_steps
    return ContinuousMountainCarTask(MountainCarEnv(render_mode=render_mode), task, task_id=task_id)


for _id, _task in ((RIGHT_FLAG_ID, "right_flag"), (LEFT_HILL_ID, LEFT_HILL.name),
                  (VALLEY_PARK_ID, VALLEY_PARK.name)):
    if _id not in gym.registry:
        gym.register(id=_id, entry_point=f"{__name__}:_registered_entry_point",
                     max_episode_steps=200, kwargs={"task": _task})
