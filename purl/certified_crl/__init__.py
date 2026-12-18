"""Certified continual reinforcement learning: certified lower bounds on every task's return, retained across tasks.

After training on task j, a box of actor parameters around the trained actor is certified: interval bounds through
the ReLU network give the actions every policy in the box may choose, and a robust value iteration over them lower-
bounds the task's expected return for every policy in the box. Later tasks train inside the intersection of the
boxes (projected gradient descent: clamp the actor after every optimiser step), so every earlier guarantee holds after
every later task. The model of a task is either known (exact) or a confidence set of models estimated from data.

Public API
----------
* Networks and bounds (``networks``, ``bounds``): :func:`check_actor`, :func:`forward`, :func:`free_parameters`,
  :func:`gap_bounds`, :func:`greedy_allowed`, :func:`probability_bounds`, :func:`to_float32_box`,
  :func:`float32_deployment_check`.
* Dense tabular models (``tabular``; dicts with ``terminal``, a single ``start`` state, ``P`` or ``next`` or a
  confidence set ``P_lo``/``P_hi``/``R_lo``): :func:`backup`, :func:`interval_min`, :func:`greedy_certificate`,
  :func:`sampled_certificate`, :func:`exact_return`, :func:`point_certificate`, :func:`box_certificate`.
* Box search on tabular models (``box_search``): :func:`grow_box`, :func:`grow_certified_orthotope`,
  :func:`grow_sampled_orthotope`, :func:`certify_source`, :func:`certify_with_fallback`,
  :func:`state_distribution_fisher`, :func:`fisher_box_weights`.
* Sparse exact models and retention (``exact_model``, ``retention``): :class:`ExactTaskModel`,
  :func:`retention_target`, :data:`BOX_SETTINGS`, :func:`certify_task`, :func:`search_box`, :func:`intersect`,
  :func:`region_certificate`, :func:`inside`.
* Confidence sets (``confidence``): :func:`kl_interval`, :class:`Kernel`, :func:`confidence_set`,
  :func:`worst_expectation`, :func:`robust_values`, :func:`robust_bound`, and the learned rest of the task:
  :func:`learned_task_spec` (:func:`reward_lower_bound`, :func:`observed_goals`, :func:`start_set`,
  :func:`worst_start`); upper bounds from the same sets (:func:`learned_upper_spec`, :func:`robust_upper_values`,
  :func:`robust_upper_bound`, :func:`reward_interval`, :func:`possible_goals`); :class:`ConfidenceModel`, a task learned
  from data, which :func:`certify_task_confidence` certifies against.

``tabular.kappa_action_sets`` and ``exact_model.kappa_action_sets`` are two variants (dense dict and sparse models);
import them from their modules.
"""

from __future__ import annotations

from .bounds import gap_bounds, greedy_allowed, probability_bounds
from .box_search import (
    certify_source,
    certify_with_fallback,
    fisher_box_weights,
    grow_box,
    grow_certified_orthotope,
    grow_sampled_orthotope,
    state_distribution_fisher,
)
from .confidence import (
    ConfidenceModel,
    Kernel,
    confidence_set,
    kl_interval,
    learned_task_spec,
    learned_upper_spec,
    observed_goals,
    possible_goals,
    reward_interval,
    reward_lower_bound,
    robust_bound,
    robust_upper_bound,
    robust_upper_values,
    robust_values,
    start_set,
    worst_expectation,
    worst_start,
)
from .exact_model import ExactTaskModel, retention_target
from .networks import (
    check_actor,
    float32_deployment_check,
    forward,
    free_parameters,
    to_float32_box,
)
from .retention import (
    BOX_SETTINGS,
    certify_task,
    certify_task_confidence,
    inside,
    intersect,
    region_certificate,
    search_box,
)
from .tabular import (
    backup,
    box_certificate,
    exact_return,
    greedy_certificate,
    interval_min,
    point_certificate,
    sampled_certificate,
)

__all__ = [
    "BOX_SETTINGS",
    "ConfidenceModel",
    "ExactTaskModel",
    "Kernel",
    "backup",
    "box_certificate",
    "certify_source",
    "certify_task",
    "certify_task_confidence",
    "certify_with_fallback",
    "check_actor",
    "confidence_set",
    "exact_return",
    "fisher_box_weights",
    "float32_deployment_check",
    "forward",
    "free_parameters",
    "gap_bounds",
    "greedy_allowed",
    "greedy_certificate",
    "grow_box",
    "grow_certified_orthotope",
    "grow_sampled_orthotope",
    "inside",
    "interval_min",
    "intersect",
    "kl_interval",
    "learned_task_spec",
    "learned_upper_spec",
    "observed_goals",
    "point_certificate",
    "possible_goals",
    "probability_bounds",
    "region_certificate",
    "retention_target",
    "reward_interval",
    "reward_lower_bound",
    "robust_bound",
    "robust_upper_bound",
    "robust_upper_values",
    "robust_values",
    "sampled_certificate",
    "search_box",
    "start_set",
    "state_distribution_fisher",
    "to_float32_box",
    "worst_expectation",
    "worst_start",
]
