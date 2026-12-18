"""Discretised MountainCar from Voloshin et al. (2022), Appendix E.1.

Voloshin, Le, Chaudhuri and Yue (NeurIPS 2022), "Policy Optimization with Linear
Temporal Logic Constraints", discretise the MountainCar state into 32 equal
position bins and 32 geometrically spaced velocity bins. A transition from a
discrete state samples a continuous state uniformly from its bin, applies one
step of the original MountainCar physics, and discretises the result:

    (x, v)   ~ Uniform(Bin(s))
    (x', v') = f_MountainCar(x, v, a)
    s'       = Discretize(x', v')

No continuous state survives between steps, so the discrete process is a
Markov chain on the bins. The original dynamics are deterministic; this chain is
stochastic.

The velocity edges, the zero-velocity bin and the goal labelling of the bin that
straddles the flag are not given in the paper. They are implementation choices
here, documented in README.md.
"""

from __future__ import annotations

from typing import Any

import gymnasium as gym
import numpy as np
from gymnasium import spaces

# MountainCar-v0 constants (gymnasium.envs.classic_control.MountainCarEnv).
MIN_POSITION = -1.2
MAX_POSITION = 0.6
MAX_SPEED = 0.07
GOAL_POSITION = 0.5
FORCE = 0.001
GRAVITY = 0.0025
INITIAL_POSITION_RANGE = (-0.6, -0.4)

N_ACTIONS = 3  # 0: accelerate left, 1: do nothing, 2: accelerate right

# How a position bin is labelled "goal" relative to the flag at x = 0.5.
#   midpoint:  bin midpoint >= 0.5 (default)
#   contained: whole bin at or beyond the flag (lower edge >= 0.5)
#   overlap:   bin contains some position >= 0.5 (upper edge > 0.5)
GOAL_CONVENTIONS = ("midpoint", "contained", "overlap")


def mountain_car_step(
    position: Any, velocity: Any, action: Any
) -> tuple[np.ndarray, np.ndarray]:
    """Apply one step of MountainCar-v0 physics, vectorised over NumPy arrays.

    Follows ``MountainCarEnv.step`` operation by operation in float64, including
    velocity clipping, position clipping and the left-wall velocity reset. The
    cosine comes from NumPy rather than ``math``.
    """
    position = np.asarray(position, dtype=np.float64)
    velocity = np.asarray(velocity, dtype=np.float64)
    action = np.asarray(action)
    velocity = velocity + ((action - 1) * FORCE + np.cos(3 * position) * (-GRAVITY))
    velocity = np.clip(velocity, -MAX_SPEED, MAX_SPEED)
    position = np.clip(position + velocity, MIN_POSITION, MAX_POSITION)
    velocity = np.where((position == MIN_POSITION) & (velocity < 0), 0.0, velocity)
    return position, velocity


def geometric_velocity_edges(
    n_bins: int = 32, ratio: float = 1.3, max_speed: float = MAX_SPEED
) -> np.ndarray:
    """Return ``n_bins + 1`` velocity edges, symmetric about zero.

    Each half of ``[-max_speed, max_speed]`` holds ``n_bins // 2`` bins. On the
    positive half, bin k (counting outward from zero) has width
    ``w0 * ratio**k``, with ``w0`` chosen so the widths sum to ``max_speed``.
    The negative half is the mirror image, so zero is always an edge.
    ``ratio == 1`` gives uniform bins.
    """
    if isinstance(n_bins, bool) or not isinstance(n_bins, (int, np.integer)):
        raise TypeError("n_bins must be an integer.")
    if n_bins < 2 or n_bins % 2:
        raise ValueError("n_bins must be an even integer >= 2.")
    if not (np.isfinite(ratio) and ratio >= 1.0):
        raise ValueError("ratio must be a finite number >= 1.")
    half = int(n_bins) // 2
    k = np.arange(half + 1)
    if ratio == 1.0:
        fractions = k / half
    else:
        log_ratio = np.log(ratio)
        fractions = np.expm1(k * log_ratio) / np.expm1(half * log_ratio)
    positive = max_speed * fractions
    positive[0], positive[-1] = 0.0, max_speed
    edges = np.concatenate((-positive[:0:-1], positive))
    if not np.all(np.diff(edges) > 0):
        raise ValueError(
            f"ratio={ratio} is too large: some velocity bins have zero width."
        )
    return edges


class DiscreteMountainCarEnv(gym.Env):
    """MountainCar on a 32 x 32 grid with bin-resampling transitions.

    Observations are integer state ids ``n_velocity_bins * i + j`` (``32 i + j``
    by default), where ``i`` is the position bin and ``j`` the velocity bin.

    Bins are half-open, ``[low, high)``, except the last bin in each dimension,
    which also contains the upper bound. Zero velocity is the edge between the
    two central velocity bins, so it falls in bin ``n_velocity_bins // 2``.

    Every transition from a non-goal state costs 1 (reward -1). Goal states are
    absorbing with reward 0, and an episode terminates when it enters one.
    Episodes are truncated after ``max_episode_steps`` steps (None disables).
    """

    metadata = {"render_modes": ["ansi"]}

    def __init__(
        self,
        *,
        n_position_bins: int = 32,
        n_velocity_bins: int = 32,
        velocity_ratio: float = 1.3,
        goal_convention: str = "midpoint",
        max_episode_steps: int | None = 200,
        render_mode: str | None = None,
    ) -> None:
        super().__init__()
        if isinstance(n_position_bins, bool) or not isinstance(
            n_position_bins, (int, np.integer)
        ):
            raise TypeError("n_position_bins must be an integer.")
        if n_position_bins < 1:
            raise ValueError("n_position_bins must be >= 1.")
        if goal_convention not in GOAL_CONVENTIONS:
            raise ValueError(f"goal_convention must be one of {GOAL_CONVENTIONS}.")
        if max_episode_steps is not None and max_episode_steps < 1:
            raise ValueError("max_episode_steps must be >= 1 or None.")
        if render_mode is not None and render_mode not in self.metadata["render_modes"]:
            raise ValueError(f"Unsupported render_mode: {render_mode!r}")

        self.n_position_bins = int(n_position_bins)
        self.n_velocity_bins = int(n_velocity_bins)
        self.velocity_ratio = float(velocity_ratio)
        self.goal_convention = goal_convention
        self.max_episode_steps = max_episode_steps
        self.render_mode = render_mode

        self.position_edges = np.linspace(
            MIN_POSITION, MAX_POSITION, self.n_position_bins + 1
        )
        self.velocity_edges = geometric_velocity_edges(
            self.n_velocity_bins, self.velocity_ratio
        )
        self.n_states = self.n_position_bins * self.n_velocity_bins
        self.n_actions = N_ACTIONS
        self.observation_space = spaces.Discrete(self.n_states)
        self.action_space = spaces.Discrete(N_ACTIONS)

        lower, upper = self.position_edges[:-1], self.position_edges[1:]
        goal_position_bins = {
            "midpoint": (lower + upper) / 2 >= GOAL_POSITION,
            "contained": lower >= GOAL_POSITION,
            "overlap": upper > GOAL_POSITION,
        }[goal_convention]
        self.goal_states = np.repeat(goal_position_bins, self.n_velocity_bins)
        for array in (self.position_edges, self.velocity_edges, self.goal_states):
            array.setflags(write=False)

        self._state: int | None = None
        self._elapsed_steps = 0

    # ------------------------------------------------------------------
    # State encoding
    # ------------------------------------------------------------------
    def discretize_states(self, positions: Any, velocities: Any) -> np.ndarray:
        """Vectorised :meth:`discretize_state` over arrays of positions and velocities."""
        positions = np.asarray(positions, dtype=np.float64)
        velocities = np.asarray(velocities, dtype=np.float64)
        # Written so that NaN fails the check.
        if not np.all((positions >= MIN_POSITION) & (positions <= MAX_POSITION)):
            raise ValueError(f"Positions must lie in [{MIN_POSITION}, {MAX_POSITION}].")
        if not np.all((velocities >= -MAX_SPEED) & (velocities <= MAX_SPEED)):
            raise ValueError(f"Velocities must lie in [{-MAX_SPEED}, {MAX_SPEED}].")
        i = np.searchsorted(self.position_edges, positions, side="right") - 1
        j = np.searchsorted(self.velocity_edges, velocities, side="right") - 1
        i = np.minimum(i, self.n_position_bins - 1)
        j = np.minimum(j, self.n_velocity_bins - 1)
        return i * self.n_velocity_bins + j

    def discretize_state(self, position: float, velocity: float) -> int:
        """Map a continuous ``(position, velocity)`` to its discrete state id."""
        return int(self.discretize_states(position, velocity).item())

    def encode_state(self, position_bin: int, velocity_bin: int) -> int:
        """Return the state id ``n_velocity_bins * position_bin + velocity_bin``."""
        if not (
            0 <= position_bin < self.n_position_bins
            and 0 <= velocity_bin < self.n_velocity_bins
        ):
            raise ValueError(
                f"Bin indices out of range: ({position_bin}, {velocity_bin})."
            )
        return int(position_bin) * self.n_velocity_bins + int(velocity_bin)

    def decode_state(self, state_id: int) -> tuple[int, int]:
        """Return ``(position_bin, velocity_bin)`` for a state id."""
        return divmod(self._check_state(state_id), self.n_velocity_bins)

    def get_bin_bounds(
        self, state_id: int
    ) -> tuple[tuple[float, float], tuple[float, float]]:
        """Return ``((x_low, x_high), (v_low, v_high))`` for a state id."""
        i, j = self.decode_state(state_id)
        return (
            (float(self.position_edges[i]), float(self.position_edges[i + 1])),
            (float(self.velocity_edges[j]), float(self.velocity_edges[j + 1])),
        )

    def sample_continuous_state(
        self, state_id: int, rng: np.random.Generator | None = None
    ) -> np.ndarray:
        """Sample ``[position, velocity]`` uniformly from the bin of ``state_id``.

        Position and velocity are drawn independently. ``rng`` defaults to the
        environment's generator.
        """
        (x_low, x_high), (v_low, v_high) = self.get_bin_bounds(state_id)
        rng = self.np_random if rng is None else rng
        return np.array([rng.uniform(x_low, x_high), rng.uniform(v_low, v_high)])

    def is_goal(self, state_id: int) -> bool:
        return bool(self.goal_states[self._check_state(state_id)])

    # ------------------------------------------------------------------
    # Generative model
    # ------------------------------------------------------------------
    def sample_transition(
        self, state_id: int, action: int, rng: np.random.Generator | None = None
    ) -> int:
        """Sample a successor of ``(state_id, action)``.

        Leaves the episode state and step counter untouched. It does draw from
        ``rng``, which defaults to the environment's generator; pass a separate
        generator to keep the episode's random stream unchanged.
        """
        state_id = self._check_state(state_id)
        return self._sample_successor(state_id, self._check_action(action), rng)[0]

    def _sample_successor(
        self, state_id: int, action: int, rng: np.random.Generator | None
    ) -> tuple[int, bool]:
        """Return the sampled successor and whether the car hit the left wall.

        Wall contact means the physics step clipped the position to -1.2.
        """
        if self.goal_states[state_id]:
            return state_id, False
        position, velocity = self.sample_continuous_state(state_id, rng)
        next_position, next_velocity = mountain_car_step(position, velocity, action)
        return (
            self.discretize_state(next_position, next_velocity),
            bool(next_position == MIN_POSITION),
        )

    def estimate_transition_matrix(
        self,
        n_samples: int,
        *,
        sparse: bool = False,
        rng: np.random.Generator | None = None,
        max_batch_samples: int = 1_000_000,
    ) -> Any:
        """Monte Carlo estimate of ``P(s' | s, a)`` from ``n_samples`` draws per pair.

        Returns a dense array of shape ``(n_states, n_actions, n_states)`` or,
        with ``sparse=True``, a ``scipy.sparse.csr_matrix`` of shape
        ``(n_states * n_actions, n_states)`` whose row ``s * n_actions + a``
        holds ``P(. | s, a)``. That is the dense array reshaped to
        ``(-1, n_states)``.

        This is an estimate, not the true kernel. Each entry is a count
        divided by ``n_samples``, so successors with small probability can be
        missing entirely. Goal rows are exact absorbing self-loops.

        The counts match calling ``sample_transition(s, a, rng)`` ``n_samples``
        times for each non-goal ``(s, a)`` in increasing order, whatever
        ``max_batch_samples`` is (which only bounds memory).
        """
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
            # Interleaved (x, v) draws, computed as Generator.uniform does, so the
            # result does not depend on the batch size.
            u = rng.random((state.size, 2))
            x_low, x_high = self.position_edges[i], self.position_edges[i + 1]
            v_low, v_high = self.velocity_edges[j], self.velocity_edges[j + 1]
            position = x_low + (x_high - x_low) * u[:, 0]
            velocity = v_low + (v_high - v_low) * u[:, 1]
            next_state = self.discretize_states(
                *mountain_car_step(position, velocity, action)
            )
            keys, count = np.unique(
                (state * A + action) * S + next_state, return_counts=True
            )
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

    def initial_state_distribution(self) -> np.ndarray:
        """Exact distribution of the discrete start state, shape ``(n_states,)``.

        Position bin ``i`` gets the fraction of ``[-0.6, -0.4]`` it covers. The
        velocity bin is the one containing zero.
        """
        low, high = INITIAL_POSITION_RANGE
        overlap = np.clip(self.position_edges[1:], low, high) - np.clip(
            self.position_edges[:-1], low, high
        )
        zero_velocity_bin = self.decode_state(self.discretize_state(low, 0.0))[1]
        mu = np.zeros(self.n_states)
        mu[
            np.arange(self.n_position_bins) * self.n_velocity_bins + zero_velocity_bin
        ] = overlap / (high - low)
        return mu

    # ------------------------------------------------------------------
    # Gymnasium API
    # ------------------------------------------------------------------
    def reset(
        self, *, seed: int | None = None, options: dict | None = None
    ) -> tuple[int, dict[str, Any]]:
        """Start an episode from the standard MountainCar start, discretised.

        ``options={"state": state_id}`` starts from a given discrete state instead.
        """
        super().reset(seed=seed)
        options = options or {}
        if "state" in options:
            self._state = self._check_state(options["state"])
        else:
            self._state = self.discretize_state(
                self.np_random.uniform(*INITIAL_POSITION_RANGE), 0.0
            )
        self._elapsed_steps = 0
        return self._state, self._info(hit_left_wall=False)

    def step(self, action: int) -> tuple[int, float, bool, bool, dict[str, Any]]:
        if self._state is None:
            raise gym.error.ResetNeeded("Call reset() before step().")
        action = self._check_action(action)
        reward = 0.0 if self.goal_states[self._state] else -1.0
        self._state, hit_left_wall = self._sample_successor(self._state, action, None)
        self._elapsed_steps += 1
        terminated = bool(self.goal_states[self._state])
        truncated = (
            self.max_episode_steps is not None
            and self._elapsed_steps >= self.max_episode_steps
        )
        info = self._info(hit_left_wall=hit_left_wall)
        return self._state, reward, terminated, truncated, info

    def render(self) -> str | None:
        if self.render_mode != "ansi":
            if self.render_mode is None:
                gym.logger.warn(
                    "render() called without a render_mode; set render_mode='ansi'."
                )
            return None
        if self._state is None:
            return "Environment not reset."
        i, j = self.decode_state(self._state)
        (x_low, x_high), (v_low, v_high) = self.get_bin_bounds(self._state)
        goal_bins = self.goal_states[:: self.n_velocity_bins]
        track = "".join(
            "C" if k == i else ("G" if goal_bins[k] else ".")
            for k in range(self.n_position_bins)
        )
        return (
            f"state {self._state} = (position bin {i}, velocity bin {j})  "
            f"x in [{x_low:+.5f}, {x_high:+.5f})  v in [{v_low:+.6f}, {v_high:+.6f})\n"
            f"|{track}|"
        )

    def close(self) -> None:
        pass

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------
    def _check_state(self, state_id: Any) -> int:
        if isinstance(state_id, (bool, np.bool_)) or not isinstance(
            state_id, (int, np.integer)
        ):
            raise TypeError(
                f"State id must be an integer, got {type(state_id).__name__}."
            )
        if not 0 <= state_id < self.n_states:
            raise ValueError(f"State id outside [0, {self.n_states}): {state_id}")
        return int(state_id)

    def _check_action(self, action: Any) -> int:
        if isinstance(action, (bool, np.bool_)) or not self.action_space.contains(
            action
        ):
            raise ValueError(f"Invalid action {action!r}; expected 0, 1 or 2.")
        return int(action)

    def _info(self, *, hit_left_wall: bool) -> dict[str, Any]:
        i, j = divmod(self._state, self.n_velocity_bins)
        return {
            "position_bin": i,
            "velocity_bin": j,
            "is_success": bool(self.goal_states[self._state]),
            "hit_left_wall": hit_left_wall,
        }
