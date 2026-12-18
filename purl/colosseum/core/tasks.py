"""Colosseum MDPs as exact tabular tasks for the certified continual-RL pipeline.

A task is one instance of a Colosseum MDP family (``colosseum.mdp``; Conserva & Rauber, 2022): ``MiniGridRoomsEpisodic``
or ``TaxiEpisodic``, built from the settings' ``mdp`` keyword arguments and the task's Colosseum seed, which fixes the
layout (start and goal rooms of MiniGridRooms; the four landmark cells of Taxi). ``randomize_actions`` is off, so action
k means the same thing in every state, as a feature-based policy needs. The kernel P[s, a, s'], the per-transition
reward r[s, a, s'] and the start distribution mu are read exactly from the instantiated graph (``mdp.T`` / ``mdp.R``
check them), so the exact evaluations and the true-model checks of the certificates use Colosseum's own dynamics.

The environment the learner interacts with (``env.TabularTaskEnv``) steps this kernel directly: it is Colosseum's MDP
with a feature observation, episodes of ``H`` steps and no terminal state (Colosseum's episodic MDPs are continuing
within the horizon; MiniGridRooms pays 1 for every step that ends on the goal, Taxi 0.1 per move, 1 per delivery and 0
for a failed pick-up or drop-off).

Observation features (the actor's input, task id last):
- MiniGridRooms: x / (W - 1), y / (W - 1), one-hot heading (4), task id   (W = grid width);
- Taxi: taxi x / (size - 1), taxi y / (size - 1), one-hot passenger location over the task's landmark list plus an
  "aboard" flag (5), one-hot destination landmark (4), task id.
  The landmark cells differ per task, so the policy must learn where landmark k is in each task (interference), as in
  the classic Taxi where the landmarks are fixed and here move between tasks.

Training-only shaping (``potential``, ``action_shift``): Taxi's rewards (0.1 per move, 0 for a pick-up or drop-off)
make PPO settle on "always move" within a few updates and never discover a delivery (tested: unshaped, and with the
0.1 subtracted from every step, the greedy policy stays at 4.0 for 0.8-1.2M steps). The Taxi training environment
therefore pays r + c(a) + Phi(s') - Phi(s): c(a) = -0.1 on the four move actions removes the move bonus (every
non-delivery step pays 0 in training, a delivery 1), and the potential-based term (Ng et al., 1999) with
Phi(s) = scale * (aboard_bonus [passenger aboard] - Manhattan distance from the taxi to its current target, the
passenger before the pick-up and the destination after it) guides the taxi and rewards the pick-up. Potential-based
shaping leaves the optimal policy unchanged; the move-bonus removal only changes it where a useless move and a
useless pick-up tie (the trained policy may then forfeit 0.1 of true reward on such steps). Evaluation, the Monte
Carlo checks, the confidence sets and the certificates all use Colosseum's true reward; MiniGridRooms is not shaped.

Model dicts for ``certified_crl.tabular`` need a single start state, so every model gets a virtual start state s0 =
S whose every action leads to mu with reward 0 and features 0 (task id kept). The model horizon is H + 1: the exact
return from s0 is the undiscounted H-step return from mu (gamma = 1), the quantity every table reports.
"""

from __future__ import annotations

import numpy as np
import torch

FAMILIES = ("minigrid_rooms", "taxi")


def build_mdp(family: str, seed: int, mdp_kwargs: dict):
    kw = dict(mdp_kwargs)
    if family == "minigrid_rooms":
        from colosseum.mdp.minigrid_rooms.finite_horizon import MiniGridRoomsEpisodic

        return MiniGridRoomsEpisodic(seed=int(seed), randomize_actions=False, **kw)
    if family == "taxi":
        from colosseum.mdp.taxi.finite_horizon import TaxiEpisodic

        return TaxiEpisodic(seed=int(seed), **kw)  # Taxi forces randomize_actions=False itself
    raise ValueError(f"Unknown Colosseum family {family!r}; choose from {FAMILIES}.")


def _one_hot(i: int, n: int) -> list[float]:
    v = [0.0] * n
    v[i] = 1.0
    return v


def features(mdp, family: str) -> np.ndarray:
    """[S, d] float32 features of every state, in Colosseum's state index order."""
    rows = []
    if family == "minigrid_rooms":
        rooms_per_row = int(round(np.sqrt(mdp._n_rooms)))
        width = rooms_per_row * mdp._room_size + rooms_per_row - 1
        for s in range(mdp.n_states):
            node = mdp.index_to_node[s]
            rows.append([node.X / (width - 1), node.Y / (width - 1), *_one_hot(int(node.Dir), 4)])
    elif family == "taxi":
        locations = [tuple(loc) for loc in mdp.locations]
        size = int(mdp._size)
        for s in range(mdp.n_states):
            node = mdp.index_to_node[s]
            aboard = node.XPass == -1
            passenger = [0.0] * 4 if aboard else _one_hot(locations.index((node.XPass, node.YPass)), 4)
            rows.append([node.X / (size - 1), node.Y / (size - 1), *passenger, float(aboard),
                         *_one_hot(locations.index((node.XDest, node.YDest)), 4)])
    else:
        raise ValueError(family)
    return np.asarray(rows, dtype=np.float32)


def potential(mdp, family: str, scale: float = 0.05, aboard_bonus: float = 5.0) -> np.ndarray | None:
    """[S] shaping potential for the training environment (Taxi only; None: no shaping):
    scale * (aboard_bonus [passenger aboard] - Manhattan distance from the taxi to its current target)."""
    if family != "taxi":
        return None
    phi = np.zeros(mdp.n_states)
    for s in range(mdp.n_states):
        n = mdp.index_to_node[s]
        if n.XPass == -1:
            phi[s] = scale * (aboard_bonus - (abs(n.X - n.XDest) + abs(n.Y - n.YDest)))
        else:
            phi[s] = -scale * (abs(n.X - n.XPass) + abs(n.Y - n.YPass))
    return phi


def action_shift(mdp, family: str) -> np.ndarray:
    """[A] constant added to the training reward of each action (Taxi: minus the move reward on the move actions)."""
    shift = np.zeros(int(mdp.n_actions))
    if family == "taxi":
        shift[:4] = -float(mdp._default_r.mean())
    return shift


def kernel(mdp) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """P [S, A, S], per-transition mean reward r [S, A, S] and start distribution mu [S], float64, from the graph."""
    S, A = int(mdp.n_states), int(mdp.n_actions)
    P = np.zeros((S, A, S))
    r = np.zeros((S, A, S))
    for node, s in mdp.node_to_index.items():
        for a, td in mdp.get_info_class(node).transition_distributions.items():
            for next_node, p in zip(td.next_nodes, td.probs):
                s2 = mdp.node_to_index[next_node]
                P[s, a, s2] += float(p)
                r[s, a, s2] = float(mdp.get_reward_distribution(node, a, next_node).mean())
    mu = np.asarray(mdp.starting_state_distribution, dtype=np.float64)
    if not np.allclose(P.sum(-1), 1.0, atol=1e-9):
        raise RuntimeError("Kernel rows do not sum to 1.")
    if not np.allclose(P, np.asarray(mdp.T, dtype=np.float64), atol=1e-6):
        raise RuntimeError("The extracted kernel differs from mdp.T.")
    if not np.allclose((P * r).sum(-1), np.asarray(mdp.R, dtype=np.float64), atol=1e-5):
        raise RuntimeError("The extracted rewards differ from mdp.R.")
    if not np.isclose(mu.sum(), 1.0):
        raise RuntimeError("The start distribution does not sum to 1.")
    return P, r, mu


def describe(mdp, family: str) -> dict:
    if family == "minigrid_rooms":
        return {"start_room": [int(v) for v in mdp.starting_room], "goal_room": [int(v) for v in mdp.goal_room],
                "goal_position": [int(v) for v in mdp.goal_position],
                "starting_states": [[int(n.X), int(n.Y), int(n.Dir)] for n in mdp.starting_nodes]}
    return {"landmarks": [[int(v) for v in loc] for loc in mdp.locations], "n_starting_states": len(mdp.starting_nodes)}


class Task:
    """One task: Colosseum instance data, the environment inputs and the exact model dict with the virtual start."""

    def __init__(self, spec: dict, family: str, mdp_kwargs: dict, horizon: int, shaping: dict | None = None):
        self.name = str(spec["name"])
        self.colosseum_seed = int(spec["seed"])
        self.task_num = float(spec["task_num"])
        self.family = family
        mdp = build_mdp(family, self.colosseum_seed, mdp_kwargs)
        if int(mdp.H) != int(horizon):
            raise ValueError(f"Colosseum set H = {mdp.H} for {self.name}, the sequence expects {horizon}.")
        self.horizon = int(horizon)
        self.P, self.r3, self.mu = kernel(mdp)
        self.feats = features(mdp, family)
        self.potential = potential(mdp, family, **(shaping or {}))
        self.action_shift = action_shift(mdp, family)
        self.description = describe(mdp, family)
        self.n_states, self.n_actions = self.P.shape[0], self.P.shape[1]
        self.model, self.live, self.x = self._model()
        del mdp

    @property
    def obs(self) -> np.ndarray:
        """[S, d + 1] float32 observations: the features and the task id."""
        return np.concatenate([self.feats, np.full((self.n_states, 1), self.task_num, dtype=np.float32)], 1)

    def _model(self):
        S, A = self.n_states, self.n_actions
        P = np.zeros((S + 1, A, S + 1))
        P[:S, :, :S] = self.P
        P[S, :, :S] = self.mu[None, :]
        reward = np.zeros((S + 1, A))
        reward[:S] = (self.P * self.r3).sum(-1)
        x = np.zeros((S + 1, self.feats.shape[1] + 1), dtype=np.float32)
        x[:S] = self.obs
        x[S, -1] = self.task_num
        model = {"name": "exact", "P": torch.tensor(P), "reward": torch.tensor(reward),
                 "terminal": torch.zeros(S + 1, dtype=torch.bool), "start": S, "gamma": 1.0,
                 "model_horizon": self.horizon + 1, "n_actions": A}
        return model, torch.arange(S + 1), torch.tensor(x).double()

    def confidence_contains_truth(self, cmodel: dict, tol: float = 1e-12) -> dict:
        """Does the confidence set contain the true MDP, on every state the set treats as live?"""
        live = (~cmodel["terminal"]).nonzero()[:, 0]
        P = self.model["P"][live]
        p_ok = bool(((P >= cmodel["P_lo"][live] - tol) & (P <= cmodel["P_hi"][live] + tol)).all())
        S = self.n_states
        r3 = torch.zeros(S + 1, self.n_actions, S + 1, dtype=torch.float64)
        r3[:S, :, :S] = torch.tensor(self.r3)
        support = P > 0
        r_ok = bool((cmodel["R_lo"][live][support] <= r3[live][support] + tol).all())
        return {"transitions_inside": p_ok, "rewards_inside": r_ok, "contains_true_mdp": p_ok and r_ok}
