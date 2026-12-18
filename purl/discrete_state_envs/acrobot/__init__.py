"""Discretised-state Acrobot (lbarazza/Tile-Coding tile coding over Gymnasium Acrobot-v1)."""

from .discrete_acrobot import (
    DISCRETE_ACROBOT_ID,
    DiscreteAcrobotEnv,
    TileCoding,
    ensure_discrete_acrobot_registered,
)

__all__ = [
    "DISCRETE_ACROBOT_ID",
    "DiscreteAcrobotEnv",
    "TileCoding",
    "ensure_discrete_acrobot_registered",
]
