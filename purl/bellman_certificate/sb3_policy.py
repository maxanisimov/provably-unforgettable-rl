"""Stable-Baselines3 PPO policy with a fixed input normalisation, and export to `MLP`."""

from __future__ import annotations

import numpy as np
import torch
from gymnasium import spaces
from stable_baselines3.common.torch_layers import BaseFeaturesExtractor
from torch import nn

from . import mountain_car as mc
from .networks import MLP


class FixedNormalisation(BaseFeaturesExtractor):
    """s_hat = (obs - CENTER) / HALF_WIDTH in float32: maps the state box onto [-1, 1]^2.

    A fixed affine map (instead of VecNormalize running statistics) keeps the deployed
    policy a fixed, exactly known function of the observation. Observation entries after the
    first two (a one-hot task ID) are passed through unchanged.
    """

    def __init__(self, observation_space: spaces.Box):
        super().__init__(observation_space, features_dim=int(observation_space.shape[0]))
        self.register_buffer("center", torch.tensor(mc.CENTER, dtype=torch.float32))
        self.register_buffer("scale", torch.tensor(mc.HALF_WIDTH, dtype=torch.float32))

    def forward(self, obs: torch.Tensor) -> torch.Tensor:
        s = (obs[:, :2] - self.center) / self.scale
        return torch.cat([s, obs[:, 2:]], dim=1) if obs.shape[1] > 2 else s


def policy_kwargs(hidden=(32, 32), vf_hidden=(64, 64)):
    return dict(
        features_extractor_class=FixedNormalisation,
        net_arch=dict(pi=list(hidden), vf=list(vf_hidden)),
        activation_fn=nn.ReLU,
    )


def export_policy(model) -> MLP:
    """Extract the actor (features -> pi MLP -> action logits) as float64 arrays."""
    pol = model.policy
    fe = pol.features_extractor if hasattr(pol, "features_extractor") else pol.pi_features_extractor
    linears = [m for m in pol.mlp_extractor.policy_net if isinstance(m, nn.Linear)]
    linears.append(pol.action_net)
    for m in pol.mlp_extractor.policy_net:
        assert isinstance(m, (nn.Linear, nn.ReLU)), m
    ws = [lin.weight.detach().cpu().double().numpy().copy() for lin in linears]
    bs = [lin.bias.detach().cpu().double().numpy().copy() for lin in linears]
    n_tasks = int(pol.observation_space.shape[0]) - 2
    return MLP(ws, bs, fe.center.cpu().double().numpy().copy(),
               fe.scale.cpu().double().numpy().copy(), n_tasks=n_tasks)


def sb3_action_probs(model, states: np.ndarray) -> np.ndarray:
    obs = torch.as_tensor(np.asarray(states, dtype=np.float32))
    with torch.no_grad():
        dist = model.policy.get_distribution(obs)
        return dist.distribution.probs.cpu().numpy()
