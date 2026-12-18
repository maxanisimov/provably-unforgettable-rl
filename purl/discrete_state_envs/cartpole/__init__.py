"""Discretised-state CartPole (nhan-dam/rl-foundations binning over Gymnasium CartPole-v1)."""

from .discrete_cartpole import (
    DISCRETE_CARTPOLE_ID,
    N_STATES,
    DiscreteCartPoleEnv,
    ensure_discrete_cartpole_registered,
)

__all__ = [
    "DISCRETE_CARTPOLE_ID",
    "N_STATES",
    "DiscreteCartPoleEnv",
    "ensure_discrete_cartpole_registered",
]
