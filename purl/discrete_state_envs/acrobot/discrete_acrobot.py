"""Acrobot observed only through the tile coding of lbarazza/Tile-Coding.

The discretisation reproduces lbarazza/Tile-Coding at commit
07fa8408dd7cb87776291244bce6f948295f4b53 exactly: ``create_tiling_grid`` and
``discretize`` from ``tiles.py`` (lines 3-33 and 63-79), applied with the three
tilings of ``main.py`` (lines 8-10) to the Acrobot-v1 observation
``[cos t1, sin t1, cos t2, sin t2, dt1, dt2]``. Those functions fill in the
skeleton of Udacity's deep-reinforcement-learning ``tile-coding/Tile_Coding.ipynb``
exercise (MIT).

Each tiling splits every dimension of the observation box into 10 equal bins,
shifted by a per-tiling offset::

    split_k = (k * (high - low) / 10 + low) + offset,   k = 1..9
    tile index = np.digitize(s, splits)                  in 0..9

``low`` and ``high`` are the float32 bounds of the Acrobot-v1 observation space
(+-1, +-4 pi, +-9 pi), and values outside the splits fall into the end bins. A
step therefore yields one 6-D tile per tiling, three in all.

The finest discrete state carrying the same information as the three tiles is
the cell of the overlay of the three grids: per dimension, the intervals between
all distinct split points. Tilings 0 and 1 share the offset 0.6 on dt2, so that
dimension has 19 overlay intervals and the others 28; the overlay has
28**5 * 19 = 326,996,992 cells, far fewer of them reachable because each
(cos, sin) pair lies on the unit circle. ``tilings=(0,)`` keeps a single grid of
10**6 cells instead.

Dynamics, reward and termination are Gymnasium ``Acrobot-v1`` with default
parameters: book dynamics, reward -1 per step and 0 on reaching the goal height,
and a 500-step limit. This is an observation aggregation, not a finite MDP: the
continuous state persists and the process is not Markov in the cells.

Sources (see README.md in this folder for full references):

- Tile coding: https://github.com/lbarazza/Tile-Coding/tree/07fa8408dd7cb87776291244bce6f948295f4b53
- Skeleton: https://github.com/udacity/deep-reinforcement-learning/blob/master/tile-coding/Tile_Coding.ipynb
- Dynamics: Gymnasium ``Acrobot-v1`` (``gymnasium/envs/classic_control/acrobot.py``,
  RLPy, Alborz Geramifard et al.), after Sutton (1996) and Sutton and Barto (2018).
"""

from __future__ import annotations

from typing import Any

import gymnasium as gym
import numpy as np
from gymnasium.envs.classic_control.acrobot import AcrobotEnv
from gymnasium.envs.registration import register, registry

DISCRETE_ACROBOT_ID = "DiscreteAcrobot-v0"

# The Acrobot-v1 observation bounds, float32 as in the observation space the
# reference passes to create_tilings.
OBS_HIGH = np.array(
    [1.0, 1.0, 1.0, 1.0, AcrobotEnv.MAX_VEL_1, AcrobotEnv.MAX_VEL_2], dtype=np.float32
)
OBS_LOW = -OBS_HIGH
N_BINS = 10
# tiling_specs offsets of the reference main.py; every tiling uses 10 bins per dimension.
TILING_OFFSETS = (
    (-0.08, -0.06, -0.04, -0.02, 0.9, 0.6),
    (0.02, 0.0, -0.02, -0.04, -0.5, 0.6),
    (-0.06, -0.04, 0.0, -0.06, -0.8, -0.6),
)
TILES_PER_TILING = N_BINS ** len(OBS_HIGH)  # 10**6
# Features centre each tile index: (index - 4.5) / 4.5 in [-1, 1].
FEATURE_CENTRE = (N_BINS - 1) / 2


def tiling_splits(offsets: Any) -> np.ndarray:
    """Split points of one tiling, shape (6, 9), with the reference's arithmetic.

    The reference computes ``(high - low) / bins`` in float32 then float64, and
    ``nstep * step + low + offset`` left to right in float64.
    """

    step = (OBS_HIGH - OBS_LOW) / np.asarray((N_BINS,) * len(OBS_HIGH))
    k = np.arange(1, N_BINS)[None, :]
    splits = k * step[:, None] + OBS_LOW[:, None]
    return splits + np.asarray(offsets, dtype=np.float64)[:, None]


TILING_SPLITS = np.stack([tiling_splits(offsets) for offsets in TILING_OFFSETS])
TILING_SPLITS.setflags(write=False)


class TileCoding:
    """Tile indices, tile ids and overlay cells for a subset of the three tilings."""

    def __init__(self, tilings: tuple[int, ...] = (0, 1, 2)) -> None:
        tilings = tuple(int(t) for t in tilings)
        if not tilings or len(set(tilings)) != len(tilings) or not set(tilings) <= {0, 1, 2}:
            raise ValueError("tilings must be distinct indices from {0, 1, 2}.")
        self.tilings = tilings
        self.splits = TILING_SPLITS[list(tilings)]  # (T, 6, 9)
        self.merged = tuple(
            np.unique(self.splits[:, d, :]) for d in range(len(OBS_HIGH))
        )
        self.cell_radices = tuple(len(m) + 1 for m in self.merged)
        self.n_cells = int(np.prod(self.cell_radices, dtype=np.int64))
        # tile_of_cell[d][t, k]: tile index of tiling t on overlay interval k of dimension d.
        self.tile_of_cell = tuple(
            np.stack(
                [
                    np.concatenate(
                        ([0], np.searchsorted(self.splits[t, d], self.merged[d], side="right"))
                    )
                    for t in range(len(tilings))
                ]
            )
            for d in range(len(OBS_HIGH))
        )

    def tiles(self, observation: Any) -> np.ndarray:
        """Tile indices of shape (..., T, 6), each in 0..9 (the reference's tile_encode)."""
        obs = np.asarray(observation, dtype=np.float64)
        return np.stack(
            [
                np.stack(
                    [np.digitize(obs[..., d], self.splits[t, d]) for d in range(obs.shape[-1])],
                    axis=-1,
                )
                for t in range(len(self.tilings))
            ],
            axis=-2,
        ).astype(np.int64)

    def tile_ids(self, tiles: Any) -> np.ndarray:
        """Per-tiling tile id in [0, 10**6), first dimension most significant."""
        tiles = np.asarray(tiles, dtype=np.int64)
        return np.ravel_multi_index(tuple(np.moveaxis(tiles, -1, 0)), (N_BINS,) * tiles.shape[-1])

    def cell_bins(self, observation: Any) -> np.ndarray:
        """Overlay interval of each dimension, shape (..., 6)."""
        obs = np.asarray(observation, dtype=np.float64)
        return np.stack(
            [np.digitize(obs[..., d], self.merged[d]) for d in range(obs.shape[-1])], axis=-1
        ).astype(np.int64)

    def cell_id(self, cell_bins: Any) -> np.ndarray | int:
        bins = np.asarray(cell_bins, dtype=np.int64)
        state = np.ravel_multi_index(tuple(np.moveaxis(bins, -1, 0)), self.cell_radices)
        return int(state) if np.ndim(state) == 0 else state

    def cell_bins_of(self, cell_id: Any) -> np.ndarray:
        return np.stack(np.unravel_index(np.asarray(cell_id, dtype=np.int64), self.cell_radices), axis=-1)

    def cell_to_tiles(self, cell_bins: Any) -> np.ndarray:
        """Tile indices (..., T, 6) of every point in the given overlay cell."""
        bins = np.asarray(cell_bins, dtype=np.int64)
        columns = [self.tile_of_cell[d][:, bins[..., d]] for d in range(bins.shape[-1])]
        return np.moveaxis(np.stack(columns, axis=-1), 0, -2)  # (T, ..., 6) -> (..., T, 6)


def tiles_to_features(tiles: Any) -> np.ndarray:
    """Concatenate the centred tile indices of all tilings, tiling-major."""
    tiles = np.asarray(tiles, dtype=np.float64)
    flat = tiles.reshape(tiles.shape[:-2] + (-1,))
    return ((flat - FEATURE_CENTRE) / FEATURE_CENTRE).astype(np.float32)


def features_to_tiles(features: Any, n_tilings: int) -> np.ndarray:
    scaled = np.asarray(features, dtype=np.float64) * FEATURE_CENTRE + FEATURE_CENTRE
    flat = np.rint(scaled).astype(np.int64)
    return flat.reshape(flat.shape[:-1] + (n_tilings, len(OBS_HIGH)))


class DiscreteAcrobotEnv(gym.Env):
    """Acrobot whose observation is its tile code.

    ``observation_mode``:

    - ``"features"`` (default): the centred tile indices of all tilings,
      ``(index - 4.5) / 4.5``, as a float32 vector of length ``6 * len(tilings)``.
    - ``"tiles"``: the tile id of each tiling, ``MultiDiscrete([10**6] * len(tilings))``.
    - ``"index"``: the overlay cell id, ``Discrete(n_cells)``.

    All three are invertible encodings of the same information. ``info`` carries
    ``state_id`` (overlay cell), ``tiles``, ``tile_ids`` and
    ``continuous_observation``.
    """

    metadata = AcrobotEnv.metadata

    def __init__(
        self,
        observation_mode: str = "features",
        tilings: tuple[int, ...] = (0, 1, 2),
        render_mode: str | None = None,
        **acrobot_kwargs: Any,
    ) -> None:
        if observation_mode not in ("features", "tiles", "index"):
            raise ValueError("observation_mode must be 'features', 'tiles' or 'index'.")
        self.coding = TileCoding(tilings)
        self.acrobot = AcrobotEnv(render_mode=render_mode, **acrobot_kwargs)
        self.render_mode = render_mode
        self.observation_mode = observation_mode
        self.action_space = self.acrobot.action_space
        n_tilings = len(self.coding.tilings)
        if observation_mode == "features":
            self.observation_space = gym.spaces.Box(
                -1.0, 1.0, shape=(n_tilings * len(OBS_HIGH),), dtype=np.float32
            )
        elif observation_mode == "tiles":
            self.observation_space = gym.spaces.MultiDiscrete([TILES_PER_TILING] * n_tilings)
        else:
            self.observation_space = gym.spaces.Discrete(self.coding.n_cells)

    def _encode(self, observation: np.ndarray, info: dict) -> tuple[Any, dict]:
        tiles = self.coding.tiles(observation)
        tile_ids = self.coding.tile_ids(tiles)
        state = self.coding.cell_id(self.coding.cell_bins(observation))
        info = {
            **info,
            "state_id": state,
            "tiles": tuple(tuple(int(i) for i in row) for row in tiles),
            "tile_ids": tuple(int(i) for i in tile_ids),
            "continuous_observation": np.array(observation, dtype=np.float32),
        }
        if self.observation_mode == "index":
            return state, info
        if self.observation_mode == "tiles":
            return np.asarray(tile_ids, dtype=np.int64), info
        return tiles_to_features(tiles), info

    def reset(
        self, *, seed: int | None = None, options: dict[str, Any] | None = None
    ) -> tuple[Any, dict]:
        super().reset(seed=seed)
        observation, info = self.acrobot.reset(seed=seed, options=options)
        return self._encode(observation, info)

    def step(self, action: Any) -> tuple[Any, float, bool, bool, dict]:
        observation, reward, terminated, truncated, info = self.acrobot.step(action)
        encoded, info = self._encode(observation, info)
        return encoded, float(reward), bool(terminated), bool(truncated), info

    def render(self) -> Any:
        return self.acrobot.render()

    def close(self) -> None:
        self.acrobot.close()


def ensure_discrete_acrobot_registered() -> None:
    if DISCRETE_ACROBOT_ID not in registry:
        register(
            id=DISCRETE_ACROBOT_ID,
            entry_point=f"{__name__}:DiscreteAcrobotEnv",
            max_episode_steps=500,
            reward_threshold=-100.0,
        )


ensure_discrete_acrobot_registered()
