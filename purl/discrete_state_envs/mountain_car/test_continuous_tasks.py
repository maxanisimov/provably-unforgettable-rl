"""Tests for the continuous-state MountainCar task environments."""

from __future__ import annotations

import warnings

import gymnasium as gym
import numpy as np
import pytest
from purl.discrete_state_envs.mountain_car.continual_tasks import LEFT_HILL, RIGHT_FLAG, VALLEY_PARK
from purl.discrete_state_envs.mountain_car.continuous_tasks import (
    LEFT_HILL_ID,
    VALLEY_PARK_ID,
    ContinuousMountainCarTask,
    make_continuous_task,
    task_goal,
)
from gymnasium.envs.classic_control.mountain_car import MountainCarEnv
from gymnasium.utils.env_checker import check_env


def brake(obs):
    """Push against the velocity, coast when nearly stopped."""
    v = obs[1]
    return 0 if v > 1e-3 else (2 if v < -1e-3 else 1)


def pump(obs):
    """Energy pumping: push along the velocity (push right when at rest)."""
    return 2 if obs[1] >= 0 else 0


def test_right_flag_reproduces_mountaincar_v0():
    rng = np.random.default_rng(0)
    for seed in range(5):
        ref = gym.make("MountainCar-v0")
        env = make_continuous_task(RIGHT_FLAG, task_id=False)
        o_ref, _ = ref.reset(seed=seed)
        o, _ = env.reset(seed=seed)
        assert np.array_equal(o, o_ref)
        for _ in range(300):
            a = int(rng.integers(3)) if rng.random() < 0.3 else pump(o)
            step_ref = ref.step(a)
            step = env.step(a)
            assert np.array_equal(step[0], step_ref[0])
            assert step[1:4] == step_ref[1:4]
            o = step[0]
            if step[2] or step[3]:
                break


def test_left_hill_has_mountaincar_physics_and_left_goal():
    rng = np.random.default_rng(1)
    reached = 0
    for seed in range(10):
        base = MountainCarEnv()  # no termination enforced: step it alongside
        env = make_continuous_task(LEFT_HILL, max_episode_steps=None)
        o_base, _ = base.reset(seed=seed)
        o, _ = env.reset(seed=seed)
        assert np.array_equal(o[:2], o_base) and np.array_equal(o[2:], [0, 1, 0])
        for t in range(1000):
            a = int(rng.integers(3)) if rng.random() < 0.2 else pump(o)
            o_base, *_ = base.step(a)
            o, r, term, trunc, info = env.step(a)
            assert np.array_equal(o[:2], o_base) and r == -1.0 and not trunc
            x, v = env.unwrapped.state
            assert term == bool(x <= -1.0) == info["is_success"]
            if term:
                break
        reached += term
    # noisy pumping can overshoot to the right edge (x = 0.6), past the hilltop at x = pi/6,
    # where pushing along the velocity keeps the car pinned; most seeds still reach the goal
    assert reached >= 5


def test_right_edge_is_hard_to_leave_without_the_flag():
    """Past the hilltop the slope pulls right, so pushing left at full speed escapes slowly."""
    env = make_continuous_task(LEFT_HILL, max_episode_steps=None)
    env.reset(seed=0)
    env.unwrapped.state = np.array([0.6, 0.07])
    for _ in range(100):
        env.step(0)
    x, v = env.unwrapped.state
    assert x == 0.6 and v > 0


def test_left_hill_ignores_the_right_flag():
    env = make_continuous_task(LEFT_HILL, max_episode_steps=None)
    env.reset(seed=0)
    env.unwrapped.state = np.array([0.48, 0.03])  # crosses x >= 0.5 moving right
    _, _, term, _, _ = env.step(2)
    x, v = env.unwrapped.state
    assert x >= 0.5 and v >= 0 and not term


def test_left_hill_is_solved_within_200_steps_by_energy_pumping():
    env = gym.make(LEFT_HILL_ID)
    lengths = []
    for seed in range(50):
        o, _ = env.reset(seed=seed)
        for t in range(1, 201):
            o, _, term, trunc, _ = env.step(pump(o))
            if term or trunc:
                break
        assert term and not trunc
        lengths.append(t)
    assert max(lengths) < 200


def test_registration_and_time_limit():
    env = gym.make(LEFT_HILL_ID)
    assert env.spec.max_episode_steps == 200
    assert env.unwrapped.goal_position == -1.0  # flag drawn at the goal edge
    env.reset(seed=0)
    for t in range(1, 201):
        _, _, term, trunc, _ = env.step(1)  # doing nothing never reaches x <= -1.0
        assert not term
        if trunc:
            break
    assert t == 200 and trunc


def test_untruncated_version_runs_past_200_steps():
    env = make_continuous_task(LEFT_HILL, max_episode_steps=None)
    env.reset(seed=0)
    for _ in range(500):
        _, _, term, trunc, _ = env.step(1)
        assert not term and not trunc


def test_start_range_of_other_tasks():
    env = make_continuous_task(VALLEY_PARK)
    for seed in range(20):
        o, _ = env.reset(seed=seed)
        assert 0.2 <= o[0] <= 0.4 and o[1] == 0.0


def test_task_id_observation_and_option_to_remove_it():
    for env_id, index in (("MountainCarRightFlag-v0", 0), (LEFT_HILL_ID, 1)):
        env = gym.make(env_id)
        o, _ = env.reset(seed=3)
        assert o.shape == (5,) and o.dtype == np.float32 and env.observation_space.contains(o)
        assert np.array_equal(o[2:], np.eye(3, dtype=np.float32)[index])
        o, *_ = env.step(2)
        assert np.array_equal(o[2:], np.eye(3, dtype=np.float32)[index])
        plain = gym.make(env_id, task_id=False)
        p, _ = plain.reset(seed=3)
        assert p.shape == (2,)
        p2, *_ = plain.step(2)
        assert np.array_equal(p2, o[:2])
    with pytest.raises(ValueError):
        make_continuous_task("right_flag_weak_steep")  # not in the task-ID sequence
    make_continuous_task("right_flag_weak_steep", task_id=False)


def test_gymnasium_env_checker():
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")  # check_env notes that the environment is wrapped
        check_env(make_continuous_task(LEFT_HILL, max_episode_steps=None), skip_render_check=True)
        check_env(make_continuous_task(LEFT_HILL, max_episode_steps=None, task_id=False),
                  skip_render_check=True)
    with pytest.raises(TypeError):
        ContinuousMountainCarTask(gym.make("CartPole-v1"), LEFT_HILL)


def test_valley_park_registration_start_and_task_id():
    env = gym.make(VALLEY_PARK_ID)
    assert env.spec.max_episode_steps == 200
    for seed in range(20):
        o, _ = env.reset(seed=seed)
        ref = MountainCarEnv()
        o_ref, _ = ref.reset(seed=seed, options={"low": 0.2, "high": 0.4})
        assert np.array_equal(o[:2], o_ref) and 0.2 <= o[0] <= 0.4 and o[1] == 0.0
        assert np.array_equal(o[2:], [0, 0, 1])
    p, _ = gym.make(VALLEY_PARK_ID, task_id=False).reset(seed=0)
    assert p.shape == (2,)


def test_valley_park_physics_and_goal():
    rng = np.random.default_rng(2)
    for seed in range(10):
        base = MountainCarEnv()
        env = make_continuous_task(VALLEY_PARK, max_episode_steps=None)
        o_base, _ = base.reset(seed=seed, options={"low": 0.2, "high": 0.4})
        o, _ = env.reset(seed=seed)
        for _ in range(1000):
            a = int(rng.integers(3)) if rng.random() < 0.3 else brake(o)
            o_base, *_ = base.step(a)
            o, r, term, trunc, info = env.step(a)
            assert np.array_equal(o[:2], o_base) and r == -1.0 and not trunc
            x, v = env.unwrapped.state
            expected = (-0.65 <= x <= -0.4) and abs(v) <= 8e-4
            assert term == expected == info["is_success"] == bool(task_goal(VALLEY_PARK, x, v))
            if term:
                break
        assert term


def test_valley_park_ignores_the_right_flag_and_needs_a_stop():
    env = make_continuous_task(VALLEY_PARK, max_episode_steps=None)
    env.reset(seed=0)
    env.unwrapped.state = np.array([0.48, 0.03])
    _, _, term, _, _ = env.step(2)
    assert env.unwrapped.state[0] >= 0.5 and not term
    env.unwrapped.state = np.array([-0.5, 0.01])  # in the valley but moving fast
    _, _, term, _, _ = env.step(1)
    assert not term


def test_valley_park_braking_succeeds_and_doing_nothing_does_not():
    env = gym.make(VALLEY_PARK_ID)
    for seed in range(50):
        o, _ = env.reset(seed=seed)
        for t in range(1, 201):
            o, _, term, trunc, _ = env.step(brake(o))
            if term or trunc:
                break
        assert term and not trunc
    env.reset(seed=0)
    for t in range(1, 201):
        _, _, term, trunc, _ = env.step(1)
        assert not term
        if trunc:
            break
    assert t == 200 and trunc


def test_task_goal_is_vectorised():
    x = np.array([-0.7, -0.6, -0.5, -0.41, -0.3, 0.55])
    v = np.array([0.0, 7e-4, -9e-4, 0.0, 0.0, 0.01])
    np.testing.assert_array_equal(task_goal("valley_park", x, v),
                                  [False, True, False, True, False, False])
    np.testing.assert_array_equal(task_goal("left_hill", [-1.1, -0.9], [0.05, 0.0]), [True, False])
    check_env(make_continuous_task(VALLEY_PARK, max_episode_steps=None).unwrapped,
              skip_render_check=True)
