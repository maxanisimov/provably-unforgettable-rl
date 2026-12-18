"""Backward and forward transfer.

Backward transfer (Lopez-Paz & Ranzato 2017, GEM, eq. 3; zero-based)::

    BWT_k = (1/k) sum_{i<k} (R[k, i] - R[i, i])          BWT = BWT_{K-1}

compares each earlier task's return now with its return right after it was learned. Negative: net forgetting;
positive: training later tasks improved earlier ones. Unlike peak-based forgetting (``forgetting.py``) it ignores
intermediate stages.

Forward transfer has two variants (``variant=``), both averaged over tasks ``i = 1..K-1`` (zero-based; the papers'
``i = 2..K``):

* ``"before_training"`` (default; GEM, Lopez-Paz & Ranzato 2017, eq. 4)::

      FWT = (1/(K-1)) sum_{i=1}^{K-1} (R[i-1, i] - b_i)

  It compares task ``i``'s return *before* it is trained (after stage ``i-1``) with ``b_i``, the return of a policy
  that has seen no task, e.g. the untrained initialisation (GEM: "test accuracy for each task at random
  initialization"). It needs evaluations of every task before its own training (``R[i-1, i]``, above the diagonal). A
  protocol that only evaluates seen tasks cannot provide them, and the function raises rather than estimate them.
* ``"single_task"`` (Wang et al. 2024, continual-learning survey, eq. for FWT, based on GEM)::

      FWT = (1/(K-1)) sum_{i=1}^{K-1} (R[i, i] - J_i(pi~_i))

  It compares task ``i``'s return right *after* training on it within the sequence with ``J_i(pi~_i)``, the return
  of a reference policy trained from scratch on task ``i`` alone with the same per-task budget. Positive: earlier
  tasks helped learn task ``i``. It needs no pre-training evaluation, but it needs one single-task reference run per
  task (paired by seed).

Two further transfer metrics are separate functions with their own names:

* ``zero_shot_transfer_matrix`` / ``average_zero_shot_transfer``: CORA's zero-shot forward transfer (Powers et al.
  2022, eq. 5), ``Z_{i,j} = (r_{i,j,end} - r_{i,j-1,end}) / |r_{i,all,max}|`` for ``i > j``: the change in a *future*
  task's return caused by training task ``j``. For ``j = 0``, ``r_{i,-1,end}`` is the pre-training evaluation.
* ``learning_speed_forward_transfer``: Continual World's forward transfer (Wolczyk et al. 2021, also Kessler et al.
  2023, eq. B.3), ``FT_i = (AUC_i - AUC_i^ref) / (1 - AUC_i^ref)``. ``AUC_i`` is the normalised area under task
  ``i``'s curve while it is trained within the sequence and ``AUC_i^ref`` the same for a reference run that learns task
  ``i`` alone from scratch. It measures learning speed, not zero-shot performance, and needs normalised returns
  (performance 1 = the normalisation reference). Kessler et al. print ``1 - AUC_i`` in the denominator; Continual
  World's ``1 - AUC_i^ref`` is used here. This is not one of GEM's or CORA's definitions.
"""

from __future__ import annotations

import warnings
from typing import Any

import numpy as np

from .schemas import (
    MissingEvaluationError,
    UndefinedMetricWarning,
    as_performance_matrix,
    as_task_vector,
    check_missing_policy,
    mean_of_terms,
    report_missing,
    undefined,
)


def backward_transfer_by_task(returns: Any, *, stage: int | None = None, missing: str = "propagate") -> np.ndarray:
    """``R[k, i] - R[i, i]`` for every task ``i < k`` at ``stage`` ``k`` (default: final). Shape ``(K,)``; NaN for
    ``i >= k``."""
    R = as_performance_matrix(returns)
    check_missing_policy(missing)
    K = len(R)
    k = K - 1 if stage is None else int(stage)
    if not 0 <= k < K:
        raise ValueError(f"stage {k} out of range for {K} stages.")
    out = np.full(K, np.nan)
    labels = []
    for i in range(k):
        labels += [f"R[{s},{i}]" for s in (k, i) if np.isnan(R[s, i])]
        out[i] = R[k, i] - R[i, i]
    report_missing(labels, missing, f"backward transfer at stage {k}")
    return out


def backward_transfer(returns: Any, *, stage: int | None = None, missing: str = "propagate") -> float:
    """``BWT_k = mean_{i<k} (R[k, i] - R[i, i])`` (default: final stage). NaN with a warning at stage 0."""
    R = as_performance_matrix(returns)
    k = len(R) - 1 if stage is None else int(stage)
    if k == 0:
        return undefined("Backward transfer", "there is no earlier task at stage 0 (single-task sequences have none)")
    return mean_of_terms(backward_transfer_by_task(R, stage=k, missing=missing)[:k], missing)


def backward_transfer_by_stage(returns: Any, *, missing: str = "propagate") -> np.ndarray:
    """``BWT_k`` for every stage. Shape ``(K,)``; entry 0 is NaN by definition, without a warning."""
    R = as_performance_matrix(returns)
    out = np.full(len(R), np.nan)
    for k in range(1, len(R)):
        out[k] = mean_of_terms(backward_transfer_by_task(R, stage=k, missing=missing)[:k], missing)
    return out


def _check_pretraining_evaluations(R: np.ndarray, metric: str) -> None:
    above = R[np.arange(len(R) - 1), np.arange(1, len(R))]
    if np.isnan(above).all():
        raise MissingEvaluationError(
            f"{metric} needs each task evaluated before it is trained (R[i-1, i]), but this run has no such "
            "evaluation: its matrix is lower-triangular. Evaluate every checkpoint on the future tasks too; "
            "forward transfer cannot be computed from the seen tasks alone.")


FWT_VARIANTS = ("before_training", "single_task")


def forward_transfer_by_task(returns: Any, reference_returns: Any, *, variant: str = "before_training",
                             missing: str = "propagate") -> np.ndarray:
    """Per-task forward-transfer terms for tasks ``i >= 1``. Shape ``(K,)``; entry 0 is NaN (the average starts at
    the second task).

    * ``variant="before_training"``: ``R[i-1, i] - b_i`` with ``reference_returns = b``, the returns of a policy that
      has seen no task (e.g. the untrained initialisation).
    * ``variant="single_task"``: ``R[i, i] - J_i(pi~_i)`` with ``reference_returns[i] = J_i(pi~_i)``, the return on
      task ``i`` of a policy trained from scratch on task ``i`` alone with the same per-task budget.

    ``reference_returns[0]`` is not used by either variant.
    """
    R = as_performance_matrix(returns)
    return _fwt_terms(R, reference_returns, variant, len(R) - 1, missing)


def _fwt_terms(R: np.ndarray, reference_returns: Any, variant: str, last: int, missing: str) -> np.ndarray:
    """Forward-transfer terms of tasks ``1..last`` (NaN elsewhere); only their evaluations are required."""
    if variant not in FWT_VARIANTS:
        raise ValueError(f"variant must be one of {FWT_VARIANTS}; got {variant!r}.")
    check_missing_policy(missing)
    K = len(R)
    ref = as_task_vector(reference_returns, K, "reference_returns")
    out = np.full(K, np.nan)
    if K < 2 or last < 1:
        return out
    if variant == "before_training":
        _check_pretraining_evaluations(R[:last + 1, :last + 1], "Forward transfer (before training)")
    labels = []
    for i in range(1, last + 1):
        stage = i - 1 if variant == "before_training" else i
        if np.isnan(R[stage, i]):
            labels.append(f"R[{stage},{i}]")
        if np.isnan(ref[i]):
            labels.append(f"reference[{i}]")
        out[i] = R[stage, i] - ref[i]
    report_missing(labels, missing, f"forward transfer ({variant})")
    return out


def forward_transfer(returns: Any, reference_returns: Any, *, variant: str = "before_training",
                     stage: int | None = None, missing: str = "propagate") -> float:
    """``FWT_k = (1/k) sum_{i=1}^{k}`` of the ``variant``'s per-task terms at ``stage`` ``k`` (default: the final
    stage, giving ``FWT``; Wang et al. 2024, eq. 7 is the single-task variant at stage ``k``). NaN with a warning at
    stage 0 or for one task. With ``variant="before_training"`` it raises ``MissingEvaluationError`` when the run has
    no pre-training evaluation of tasks ``1..k``."""
    R = as_performance_matrix(returns)
    K = len(R)
    k = K - 1 if stage is None else int(stage)
    if not 0 <= k < K:
        raise ValueError(f"stage {k} out of range for {K} stages.")
    if k == 0:
        return undefined("Forward transfer", "it needs at least two tasks (no task after the first at stage 0)")
    return mean_of_terms(_fwt_terms(R, reference_returns, variant, k, missing)[1:k + 1], missing)


def forward_transfer_by_stage(returns: Any, reference_returns: Any, *, variant: str = "before_training",
                              missing: str = "propagate") -> np.ndarray:
    """``FWT_k`` for every stage. Shape ``(K,)``; entry 0 is NaN by definition, without a warning."""
    R = as_performance_matrix(returns)
    terms = _fwt_terms(R, reference_returns, variant, len(R) - 1, missing)
    out = np.full(len(R), np.nan)
    for k in range(1, len(R)):
        out[k] = mean_of_terms(terms[1:k + 1], missing)
    return out


def zero_shot_transfer_matrix(returns: Any, run_max_returns: Any, initial_returns: Any, *,
                              missing: str = "propagate") -> np.ndarray:
    """CORA ``Z[j, i] = (R[j, i] - R[j-1, i]) / |r_max_i|`` for future tasks ``i > j``; NaN elsewhere.

    ``R[-1, i]`` is ``initial_returns[i]`` (the evaluation before any training). ``run_max_returns`` is
    ``forgetting.run_maximum_returns``. Indexed ``[stage j, task i]``; CORA's tables are the transpose.
    """
    R = as_performance_matrix(returns)
    check_missing_policy(missing)
    K = len(R)
    init = as_task_vector(initial_returns, K, "initial_returns")
    scale = np.abs(as_task_vector(run_max_returns, K, "run_max_returns"))
    bad = np.flatnonzero((scale == 0) | np.isnan(scale))
    if bad.size:
        warnings.warn(f"Zero-shot transfer: |r_max| is zero or missing for tasks {bad.tolist()}; their entries are "
                      "NaN.", UndefinedMetricWarning, stacklevel=2)
        scale = scale.copy()
        scale[bad] = np.nan
    if K >= 2:
        _check_pretraining_evaluations(R, "Zero-shot forward transfer")
    Z = np.full((K, K), np.nan)
    labels = []
    for j in range(K):
        for i in range(j + 1, K):
            before = init[i] if j == 0 else R[j - 1, i]
            if np.isnan(before):
                labels.append(f"initial[{i}]" if j == 0 else f"R[{j - 1},{i}]")
            if np.isnan(R[j, i]):
                labels.append(f"R[{j},{i}]")
            Z[j, i] = (R[j, i] - before) / scale[i]
    report_missing(sorted(set(labels)), missing, "zero-shot forward transfer")
    return Z


def average_zero_shot_transfer(returns: Any, run_max_returns: Any, initial_returns: Any, *,
                               missing: str = "propagate", scale: float = 1.0) -> float:
    """Mean of ``Z[j, i]`` over all pairs ``i > j`` (CORA's summary), times ``scale`` (CORA tables: 10)."""
    R = as_performance_matrix(returns)
    if len(R) < 2:
        return undefined("Zero-shot forward transfer", "it needs at least two tasks")
    Z = zero_shot_transfer_matrix(R, run_max_returns, initial_returns, missing=missing)
    return scale * mean_of_terms(Z[np.triu_indices(len(R), 1)], missing)


def learning_speed_forward_transfer_by_task(task_auc: Any, reference_auc: Any) -> np.ndarray:
    """Continual World ``FT_i = (AUC_i - AUC_i^ref) / (1 - AUC_i^ref)`` per task, from normalised AUCs.

    Both inputs are per-task nAUCs of normalised returns (``performance.task_training_auc`` with a
    ``ReturnNormalizer``), so 1 means the reference return throughout training. Tasks with ``AUC_i^ref >= 1`` (the
    reference already at or above the normalisation reference) are undefined: NaN with a warning.
    """
    auc = np.asarray(task_auc, dtype=float)
    ref = np.asarray(reference_auc, dtype=float)
    if auc.ndim != 1 or auc.shape != ref.shape:
        raise ValueError(f"task_auc {auc.shape} and reference_auc {ref.shape} must be per-task vectors of equal length.")
    out = np.full(auc.shape, np.nan)
    ok = ref < 1.0
    if (~ok & ~np.isnan(ref)).any():
        warnings.warn(f"Learning-speed forward transfer is undefined for tasks {np.flatnonzero(~ok & ~np.isnan(ref))}"
                      " (reference AUC >= 1); NaN.", UndefinedMetricWarning, stacklevel=2)
    out[ok] = (auc[ok] - ref[ok]) / (1.0 - ref[ok])
    return out


def learning_speed_forward_transfer(task_auc: Any, reference_auc: Any, *, missing: str = "propagate") -> float:
    """Mean of ``learning_speed_forward_transfer_by_task`` over tasks."""
    auc = np.asarray(task_auc, dtype=float)
    ref = np.asarray(reference_auc, dtype=float)
    terms = learning_speed_forward_transfer_by_task(auc, ref)
    holes = [f"task {i}" for i in np.flatnonzero(np.isnan(auc) | np.isnan(ref))]
    report_missing(holes, missing, "learning-speed forward transfer")
    return mean_of_terms(terms, missing)  # undefined tasks (reference AUC >= 1) are NaN: dropped only under "omit"
