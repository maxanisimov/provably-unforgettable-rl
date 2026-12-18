"""CartPole observed only through a fixed discretisation of its state vector.

The discretisation reproduces ``OBS_BINS`` and ``_discretise`` from Nhan Dam's
nhan-dam/rl-foundations (``src/qlearning_cartpole.py``, lines 47-55 and 61-73 at
commit 2be646f428a299694b3c49574360be02dbf124c9, Apache-2.0) exactly::

    edges = linspace(-2.4, 2.4, 9)     cart position
            linspace(-3.0, 3.0, 9)     cart velocity
            linspace(-0.25, 0.25, 9)   pole angle (rad)
            linspace(-3.5, 3.5, 9)     pole angular velocity
    index = digitize(clip(s, edges[0], edges[-1]), edges) - 1

Each dimension has 8 equal bins ``[e_k, e_k+1)``, k = 0..7. A value below the
range is clipped to the bottom edge and lands in bin 0. A value at or above the
top edge is clipped to the top edge itself, which ``np.digitize`` puts in a
ninth index, 8. Every dimension therefore takes 9 values and there are
9**4 = 6,561 cells, not the 8**4 = 4,096 the reference's comment states. Index 8
holds only states at or beyond the top edge, so saturation is asymmetric: below
the range shares bin 0, above the range gets its own bin.

Dynamics, reward and termination are Gymnasium ``CartPole-v1`` with default
parameters: +1 per step, termination at |x| > 2.4 or |theta| > 12 degrees, and a
500-step limit. This is an observation aggregation, not a finite MDP: the
continuous state persists and the process is not Markov in the cells. The agent
never sees anything finer than the cell; the continuous vector is exposed in
``info`` for diagnostics only.

Sources (see README.md in this folder for full references):

- Discretisation: https://github.com/nhan-dam/rl-foundations/blob/2be646f428a299694b3c49574360be02dbf124c9/src/qlearning_cartpole.py#L47-L73
- Dynamics: Gymnasium ``CartPole-v1`` (``gymnasium/envs/classic_control/cartpole.py``),
  after Barto, Sutton and Anderson (1983) and Sutton's ``pole.c``; Towers et al.,
  "Gymnasium: A Standard Interface for Reinforcement Learning Environments",
  arXiv:2407.17032.
"""

from __future__ import annotations

from typing import Any

import gymnasium as gym
import numpy as np
from gymnasium.envs.classic_control.cartpole import CartPoleEnv
from gymnasium.envs.registration import register, registry

DISCRETE_CARTPOLE_ID = "DiscreteCartPole-v0"

# OBS_BINS of the reference, in observation order.
BIN_EDGES = (
    np.linspace(-2.4, 2.4, num=9),  # cart position
    np.linspace(-3.0, 3.0, num=9),  # cart velocity
    np.linspace(-0.25, 0.25, num=9),  # pole angle (rad)
    np.linspace(-3.5, 3.5, num=9),  # pole angular velocity
)
for _edges in BIN_EDGES:
    _edges.setflags(write=False)
# 8 regular bins plus the top-edge index 8 in each dimension.
RADICES = tuple(len(edges) for edges in BIN_EDGES)  # (9, 9, 9, 9)
N_STATES = int(np.prod(RADICES))  # 6,561
# Features centre the 8 regular bins on zero: (index - 3.5) / 3.5 in [-1, 1] for
# bins 0..7, mirror-symmetric like the physics; the top-edge index 8 maps to 9/7.
FEATURE_CENTRE = 3.5


def discretise(observation: Any) -> np.ndarray:
    """Map CartPole observation(s) of shape (..., 4) to bin indices (..., 4).

    Clipping and ``np.digitize`` run in float64, as in the reference, where the
    float32 observation is promoted against float64 edges.
    """

    obs = np.asarray(observation, dtype=np.float64)
    columns = [
        np.digitize(np.clip(obs[..., d], edges[0], edges[-1]), edges) - 1
        for d, edges in enumerate(BIN_EDGES)
    ]
    return np.stack(columns, axis=-1).astype(np.int64)


def bins_to_state(bins: Any) -> np.ndarray | int:
    """Mixed-radix state id of bins (..., 4); cart position is the most significant digit."""

    digits = np.asarray(bins, dtype=np.int64)
    state = np.ravel_multi_index(tuple(np.moveaxis(digits, -1, 0)), RADICES)
    return int(state) if np.ndim(state) == 0 else state


def state_to_bins(state: Any) -> np.ndarray:
    return np.stack(np.unravel_index(np.asarray(state, dtype=np.int64), RADICES), axis=-1)


def bins_to_features(bins: Any) -> np.ndarray:
    return (
        (np.asarray(bins, dtype=np.float64) - FEATURE_CENTRE) / FEATURE_CENTRE
    ).astype(np.float32)


def features_to_bins(features: Any) -> np.ndarray:
    scaled = np.asarray(features, dtype=np.float64) * FEATURE_CENTRE + FEATURE_CENTRE
    return np.rint(scaled).astype(np.int64)


class DiscreteCartPoleEnv(gym.Env):
    """CartPole whose observation is the discretised cell.

    ``observation_mode="features"`` (default) returns the four centred bin
    indices ``(index - 3.5) / 3.5`` as a float32 vector; ``"index"`` returns the
    integer state id in ``[0, N_STATES)``. Both are invertible encodings of the
    same cell. ``info`` carries ``state_id``, ``discrete_state`` and
    ``continuous_observation``.
    """

    metadata = CartPoleEnv.metadata

    def __init__(
        self,
        observation_mode: str = "features",
        render_mode: str | None = None,
        **cartpole_kwargs: Any,
    ) -> None:
        if observation_mode not in ("features", "index"):
            raise ValueError("observation_mode must be 'features' or 'index'.")
        self.cartpole = CartPoleEnv(render_mode=render_mode, **cartpole_kwargs)
        self.render_mode = render_mode
        self.observation_mode = observation_mode
        self.action_space = self.cartpole.action_space
        if observation_mode == "features":
            self.observation_space = gym.spaces.Box(
                low=bins_to_features(np.zeros(len(RADICES))),
                high=bins_to_features(np.asarray(RADICES) - 1),
                dtype=np.float32,
            )
        else:
            self.observation_space = gym.spaces.Discrete(N_STATES)

    def _encode(self, observation: np.ndarray, info: dict) -> tuple[Any, dict]:
        bins = discretise(observation)
        state = bins_to_state(bins)
        info = {
            **info,
            "state_id": state,
            "discrete_state": tuple(int(b) for b in bins),
            "continuous_observation": np.array(observation, dtype=np.float32),
        }
        if self.observation_mode == "index":
            return state, info
        return bins_to_features(bins), info

    def reset(
        self, *, seed: int | None = None, options: dict[str, Any] | None = None
    ) -> tuple[Any, dict]:
        super().reset(seed=seed)
        observation, info = self.cartpole.reset(seed=seed, options=options)
        return self._encode(observation, info)

    def step(self, action: Any) -> tuple[Any, float, bool, bool, dict]:
        observation, reward, terminated, truncated, info = self.cartpole.step(action)
        encoded, info = self._encode(observation, info)
        return encoded, float(reward), bool(terminated), bool(truncated), info

    def render(self) -> Any:
        return self.cartpole.render()

    def close(self) -> None:
        self.cartpole.close()


def ensure_discrete_cartpole_registered() -> None:
    if DISCRETE_CARTPOLE_ID not in registry:
        register(
            id=DISCRETE_CARTPOLE_ID,
            entry_point=f"{__name__}:DiscreteCartPoleEnv",
            max_episode_steps=500,
            reward_threshold=475.0,
        )


ensure_discrete_cartpole_registered()
