"""Certified performance retention (PPO-PGD style certified orthotopes) for the continual MountainCar sequence.

The method itself lives in the reusable package ``purl/certified_crl`` (``exact_model``: ``ExactTaskModel``,
``retention_target``, ``kappa_action_sets``; ``retention``: ``certify_task``, ``search_box``, ``intersect``,
``region_certificate``, ``inside``; with the interval bounds, box search and float32 handling of ``bounds``,
``box_search`` and ``networks``). This module adds what is MountainCar's own: ``mountain_car_task_model`` builds the
exact model of a task of the bin-resampling MountainCar (``purl/discrete_state_envs/mountain_car``) from its exact
transition kernel (``exact_transitions.py``), its goal states and its start distribution, with a cost of -1 per step
until the goal. Every name the method's users imported from here is re-exported, so they keep working.

For a box Theta of actor parameters, interval bounds through the ReLU network give, in every state s, the set A(s) of
actions that can be the greedy action for some theta in Theta. The certificate is the robust lower value over them,

    L_H = 0,    L_t(s) = 0 at the goal,    L_t(s) = min_{a in A(s)} [ -1 + sum_s' P(s' | s, a) L_{t+1}(s') ],

and mu . L_0 lower-bounds the expected 200-step return of every greedy policy in Theta (also of one that changes
between steps), on the exact model, so the guarantee is deterministic.

Retention target. Returns are negative, so the retained fraction rho applies to the steps saved against the time limit,
J + H: the guarantee for task j is J_j >= -H + rho (J_j(theta_j) + H), with J_j(theta_j) the greedy return of the actor
at the end of task j. rho = 1 means no degradation at all.

The box follows the slippery-FrozenLake recipe: kappa-optimal target action sets (actions within kappa of theta_j's
greedy action under its own Q-values, kappa the largest whose robust value still meets the target, by bisection), and an
augmented-Lagrangian log-volume search whose surrogate asks a target action to beat every other action over the whole
box. States that no policy choosing target actions can reach within H steps carry no constraint: they cannot affect
the value. Only the exact certificate of the float32-rounded box decides certification.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))

from purl.certified_crl.bounds import gap_bounds, greedy_allowed  # noqa: E402, F401
from purl.certified_crl.box_search import grow_box as _grow_box  # noqa: E402, F401
from purl.certified_crl.exact_model import ExactTaskModel, kappa_action_sets, retention_target  # noqa: E402, F401
from purl.certified_crl.networks import check_actor as _check_actor  # noqa: E402, F401
from purl.certified_crl.networks import float32_deployment_check, forward, to_float32_box  # noqa: E402, F401
from purl.certified_crl.networks import free_parameters as _free_parameters  # noqa: E402, F401
from purl.certified_crl.retention import (  # noqa: E402, F401
    BOX_SETTINGS,
    RETRY_INIT_HALF_WIDTHS,
    SEARCH_OUTER_MIN_WIDTH,
    certify_task,
    certify_task_confidence,
    grow_retention_box,
    inside,
    intersect,
    region_certificate,
    search_box,
)
from purl.discrete_state_envs.mountain_car.exact_transitions import exact_transition_matrix  # noqa: E402


def mountain_car_task_model(env, horizon: int) -> ExactTaskModel:
    """Exact model of a MountainCar task environment (``continual_tasks.ContinualMountainCarEnv``): its exact kernel,
    goal states (terminal) and start distribution, with a cost of -1 per step until the goal."""
    P = exact_transition_matrix(env)
    return ExactTaskModel(horizon, P_rows=P.reshape(-1, P.shape[0]), terminal=np.asarray(env.goal_states, dtype=bool),
                          mu=env.initial_state_distribution(), n_actions=P.shape[1])
