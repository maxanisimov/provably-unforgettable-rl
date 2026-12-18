"""Tests for the continual MountainCar task sequence."""

from __future__ import annotations

import numpy as np
import pytest
from purl.discrete_state_envs.mountain_car.continual_tasks import (
    FORGETTING_SEQUENCE,
    LEFT_HILL,
    RIGHT_FLAG,
    TASK_SEQUENCE,
    VALLEY_PARK,
    ContinualMountainCarEnv,
    MountainCarTask,
    goal_probability,
    make_task_sequence,
    optimal_policy,
    policy_return,
    reward_table,
    transfer_matrix,
)
from purl.discrete_state_envs.mountain_car.discrete_mountain_car import DiscreteMountainCarEnv, mountain_car_step
from purl.discrete_state_envs.mountain_car.exact_transitions import exact_transition_matrix
from gymnasium.utils.env_checker import check_env
from scipy.stats import binom


@pytest.fixture(scope="module")
def sequence():
    envs = make_task_sequence()
    return envs, [exact_transition_matrix(env) for env in envs]


def test_right_flag_task_reproduces_the_base_environment():
    base, task = DiscreteMountainCarEnv(), ContinualMountainCarEnv(RIGHT_FLAG)
    np.testing.assert_array_equal(task.goal_states, base.goal_states)
    np.testing.assert_array_equal(exact_transition_matrix(task), exact_transition_matrix(base))
    np.testing.assert_array_equal(
        task.estimate_transition_matrix(200, rng=np.random.default_rng(0)),
        base.estimate_transition_matrix(200, rng=np.random.default_rng(0)),
    )
    rng = np.random.default_rng(1)
    x, v, a = rng.uniform(-1.2, 0.6, 1000), rng.uniform(-0.07, 0.07, 1000), rng.integers(3, size=1000)
    for ours, theirs in zip(task.step_physics(x, v, a), mountain_car_step(x, v, a)):
        np.testing.assert_array_equal(ours, theirs)


def test_tasks_differ_in_goal_and_physics():
    right, left, weak_steep = make_task_sequence()
    left_bins = np.flatnonzero(left.goal_states[:: left.n_velocity_bins])
    np.testing.assert_array_equal(left_bins, [0, 1, 2, 3])
    np.testing.assert_array_equal(np.flatnonzero(weak_steep.goal_states), np.flatnonzero(right.goal_states))
    assert (weak_steep.force, weak_steep.gravity) == (0.0007, 0.003)
    assert (right.force, right.gravity) == (left.force, left.gravity) == (0.001, 0.0025)
    with pytest.raises(ValueError):
        ContinualMountainCarEnv(RIGHT_FLAG, goal_convention="overlap")


def test_episodes_follow_the_task(sequence):
    envs, _ = sequence
    for env in envs:
        check_env(env, skip_render_check=True)
    left = envs[1]
    goal = int(np.flatnonzero(left.goal_states)[0])
    left.reset(seed=0, options={"state": goal})
    _, reward, terminated, _, _ = left.step(0)
    assert reward == 0.0 and terminated  # absorbing goal


def test_kernels_are_distributions_and_match_sampling(sequence):
    envs, kernels = sequence
    n = 4000
    for env, P in zip(envs, kernels):
        np.testing.assert_allclose(P.sum(axis=-1), 1.0, rtol=0, atol=1e-12)
        estimate = env.estimate_transition_matrix(n, rng=np.random.default_rng(3))
        rows = ~np.repeat(env.goal_states, env.n_actions)
        E = P.reshape(-1, env.n_states)[rows]
        M = estimate.reshape(-1, env.n_states)[rows]
        assert not np.any((E == 0) & (M > 0))
        uncertain = (E > 0) & (E < 1)
        z = (M[uncertain] - E[uncertain]) / np.sqrt(E[uncertain] * (1 - E[uncertain]) / n)
        assert np.abs(z).max() < 5.5


def test_sampled_successors_follow_task_physics(sequence):
    envs, kernels = sequence
    env, P = envs[2], kernels[2]
    rng = np.random.default_rng(4)
    for s in rng.choice(np.flatnonzero(~env.goal_states), 200, replace=False):
        for a in range(env.n_actions):
            assert P[s, a, env.sample_transition(int(s), a, rng)] > 0


def test_exact_transfer_shows_imperfect_transfer_and_forgetting(sequence):
    envs, _ = sequence
    M = transfer_matrix(envs)
    np.testing.assert_allclose(
        M,
        [
            [-101.57, -196.50, -103.73],
            [-104.48, -63.71, -89.13],
            [-142.55, -193.52, -140.84],
        ],
        atol=0.01,
    )
    for k in range(len(envs)):
        assert M[k, k] == M[k].max()  # each task's own policy is best on it
    # Adaptation is needed: the previous task's policy falls short on the next.
    assert M[1, 0] < M[1, 1] - 30 and M[2, 1] < M[2, 2] - 30
    # Fully adapting to task 2 forgets task 1.
    assert M[0, 1] < M[0, 0] - 90


def test_exact_returns_match_simulation(sequence):
    envs, kernels = sequence
    env, P = envs[1], kernels[1]
    R = reward_table(env)
    policy = optimal_policy(P, R)
    exact = policy_return(P, R, policy, env.initial_state_distribution())
    returns = []
    for episode in range(2000):
        state, _ = env.reset(seed=episode)
        total, done, t = 0.0, False, 0
        while not done:
            state, reward, terminated, truncated, _ = env.step(int(policy[t, state]))
            total += reward
            t += 1
            done = terminated or truncated
        returns.append(total)
    assert abs(np.mean(returns) - exact) < 5 * np.std(returns) / np.sqrt(len(returns))


def test_sequence_order_and_names():
    assert [task.name for task in TASK_SEQUENCE] == ["right_flag", "left_hill", "right_flag_weak_steep"]
    assert [task.name for task in FORGETTING_SEQUENCE] == ["right_flag", "left_hill", "valley_park"]
    assert ContinualMountainCarEnv("left_hill").task is LEFT_HILL
    assert ContinualMountainCarEnv("valley_park").task is VALLEY_PARK


# ---------------------------------------------------------------------------
# The forgetting sequence: right_flag -> left_hill -> valley_park
# ---------------------------------------------------------------------------
@pytest.fixture(scope="module")
def forgetting():
    envs = make_task_sequence(FORGETTING_SEQUENCE)
    return envs, [exact_transition_matrix(env) for env in envs]


def test_valley_park_goal_and_start():
    env = ContinualMountainCarEnv(VALLEY_PARK)
    check_env(env, skip_render_check=True)
    goal = env.goal_states.reshape(env.n_position_bins, env.n_velocity_bins)
    np.testing.assert_array_equal(np.flatnonzero(goal.any(axis=1)), [10, 11, 12, 13])
    np.testing.assert_array_equal(np.flatnonzero(goal.any(axis=0)), [14, 15, 16, 17])
    assert goal.sum() == 16
    assert (VALLEY_PARK.force, VALLEY_PARK.gravity) == (RIGHT_FLAG.force, RIGHT_FLAG.gravity)
    # The start is at rest on the right hill, x in [0.2, 0.4]: position bins 24-28.
    mu = env.initial_state_distribution()
    np.testing.assert_array_equal(np.flatnonzero(mu), np.arange(24, 29) * env.n_velocity_bins + 16)
    assert mu.sum() == pytest.approx(1.0)
    starts = np.array([env.reset(seed=seed)[0] for seed in range(4000)])
    empirical = np.bincount(starts, minlength=env.n_states) / starts.size
    assert np.abs(empirical - mu).max() < 0.03
    assert not env.goal_states[starts].any()
    # options={"state": ...} still overrides the start.
    assert env.reset(seed=0, options={"state": 5})[0] == 5
    with pytest.raises(ValueError):
        ContinualMountainCarEnv(MountainCarTask("bad", "", start_position_range=(0.4, 0.2)))


def test_tasks_with_the_standard_start_reset_like_the_base_environment():
    base = DiscreteMountainCarEnv()
    for task in TASK_SEQUENCE:
        env = ContinualMountainCarEnv(task)
        np.testing.assert_array_equal(env.initial_state_distribution(), base.initial_state_distribution())
        for seed in range(50):
            assert env.reset(seed=seed) == base.reset(seed=seed)


def test_valley_park_kernel_matches_sampling(forgetting):
    envs, kernels = forgetting
    env, P = envs[2], kernels[2]
    np.testing.assert_allclose(P.sum(axis=-1), 1.0, rtol=0, atol=1e-12)
    goal = np.flatnonzero(env.goal_states)
    np.testing.assert_array_equal(P[goal, :, goal], 1.0)  # absorbing
    n = 4000
    estimate = env.estimate_transition_matrix(n, rng=np.random.default_rng(5))
    rows = ~np.repeat(env.goal_states, env.n_actions)
    E = P.reshape(-1, env.n_states)[rows]
    M = estimate.reshape(-1, env.n_states)[rows]
    assert not np.any((E == 0) & (M > 0))
    # Exact two-sided binomial test, Bonferroni over entries. A Gaussian z-score
    # fails here: one hit on an entry with p = 4e-6 gives z = 7.4.
    uncertain = (E > 0) & (E < 1)
    count, p = np.rint(M[uncertain] * n), E[uncertain]
    tail = 2 * np.minimum(binom.cdf(count, n, p), binom.sf(count - 1, n, p))
    assert tail.min() * uncertain.sum() > 1e-3


def test_forgetting_sequence_forgets_every_earlier_task(forgetting):
    envs, _ = forgetting
    M, G = transfer_matrix(envs, return_goal_probability=True)
    np.testing.assert_allclose(
        M,
        [
            [-101.57, -196.50, -200.00],
            [-104.48, -63.71, -200.00],
            [-200.00, -199.94, -107.30],
        ],
        atol=0.01,
    )
    np.testing.assert_allclose(
        G,
        [
            [0.9791, 0.0760, 0.0],
            [0.8158, 0.9984, 0.0],
            [0.0, 0.0024, 0.9662],
        ],
        atol=1e-4,
    )
    for k in range(len(envs)):
        assert M[k, k] == M[k].max()  # each task's own policy is best on it
        assert G[k, k] > 0.96
    # Fully adapting to a later task fails every earlier one.
    assert G[0, 1] < 0.08 and G[0, 2] < 1e-6 and G[1, 2] < 1e-6
    # The task-2 policy cannot park: task 3 needs a new skill.
    assert G[2, 1] < 0.01 and G[2, 0] < 1e-4


def test_valley_park_exact_return_matches_simulation(forgetting):
    envs, kernels = forgetting
    env, P = envs[2], kernels[2]
    R = reward_table(env)
    policy = optimal_policy(P, R)
    exact = policy_return(P, R, policy, env.initial_state_distribution())
    returns, successes = [], []
    for episode in range(2000):
        state, _ = env.reset(seed=episode)
        total, done, t = 0.0, False, 0
        while not done:
            state, reward, terminated, truncated, _ = env.step(int(policy[t, state]))
            total += reward
            t += 1
            done = terminated or truncated
        returns.append(total)
        successes.append(terminated)
    assert abs(np.mean(returns) - exact) < 5 * np.std(returns) / np.sqrt(len(returns))
    reached = goal_probability(P, env.goal_states, policy, env.initial_state_distribution())
    assert abs(np.mean(successes) - reached) < 5 * np.sqrt(reached * (1 - reached) / len(successes))
