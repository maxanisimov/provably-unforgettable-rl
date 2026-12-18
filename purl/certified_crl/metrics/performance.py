"""Average performance and learning-curve area under the curve.

* ``AP_k = (1/(k+1)) sum_{i <= k} R[k, i]`` (zero-based; the plan's ``(1/k) sum_{i=1}^k R_{k,i}``), the average return
  over the tasks seen so far after stage ``k``. The final average performance is ``AP = AP_{K-1}``, the mean over all
  ``K`` tasks of the final policy (Lopez-Paz & Ranzato 2017, "ACC"; Chaudhry et al. 2018, ``A_k``; Kessler et al.
  2023, eq. B.1).
* Learning-curve AUC: the trapezoidal integral of measured returns ``y_t`` over environment interactions ``x_t``,
  ``AUC = sum_t (y_t + y_{t+1}) / 2 * (x_{t+1} - x_t)``, and the interaction-normalised ``nAUC = AUC / (x_n - x_1)``
  (the mean height of the piecewise-linear curve). Continual World (Wolczyk et al. 2021) and Kessler et al. (2023,
  eq. B.4) use the same quantity for forward transfer, divided by the task's interaction budget ``N``; ``nAUC`` equals
  it when the curve spans the whole budget.

* Average incremental performance (Hou et al. 2019; Douillard et al. 2020; Wang et al. 2024, eq. 2):
  ``AIA_k = (1/(k+1)) sum_{l <= k} AP_l``, the running mean of ``AP_l`` over the stages so far, and
  ``AIA = AIA_{K-1}``. AP describes the policy now; AIA also rewards having been good at every earlier stage.
* Anytime-inference AUC (Koh et al. 2022, ``A_AUC = sum_n f(n * dn) * dn``): ``f`` is the performance on everything
  seen so far, measured every ``dn`` samples, so it scores a learner that can be queried at any time, not only at task
  boundaries. Here ``f(x_n)`` is the mean return over the tasks seen at checkpoint ``n`` (tasks ``0..`` the task being
  trained, the current one included), which is the RL adaptation of their accuracy on seen classes.
  ``anytime_performance_auc`` takes the right-endpoint sum ``sum_n f(x_n) (x_n - x_{n-1})`` from the start of the
  sequence (``x_{-1} = start``), which is their formula for uneven spacing. ``normalized=True`` (default) divides by
  the interactions covered, giving the mean anytime performance in return units. Koh et al. write the sum unnormalised
  but report it as a percentage.

``learning_curve_auc`` integrates whatever curve it is given. ``task_learning_curve`` selects which evaluations enter:
``window="training"`` gives task ``i``'s return while task ``i`` itself is trained (the current task only, as
Continual World's forward transfer uses), ``window="sequence"`` gives task ``i``'s return over the whole sequence
(before, during and after its own training: its continual-evaluation curve, which also shows forgetting).
"""

from __future__ import annotations

import warnings
from typing import Any

import numpy as np

from .schemas import (
    LearningCurve,
    MissingEvaluationError,
    MissingEvaluationWarning,
    as_performance_matrix,
    check_missing_policy,
    mean_of_terms,
    report_missing,
    undefined,
)


def average_performance_by_stage(returns: Any, *, missing: str = "propagate") -> np.ndarray:
    """``AP_k`` for every stage ``k``: mean of ``R[k, 0..k]`` (the tasks trained so far). Shape ``(K,)``."""
    R = as_performance_matrix(returns)
    K = len(R)
    labels = [f"R[{k},{i}]" for k in range(K) for i in range(k + 1) if np.isnan(R[k, i])]
    report_missing(labels, missing, "average performance by stage")
    return np.array([mean_of_terms(R[k, :k + 1], missing) for k in range(K)])


def final_average_performance(returns: Any, *, missing: str = "propagate") -> float:
    """``AP = (1/K) sum_i R[K-1, i]``: the final policy's mean return over all tasks."""
    R = as_performance_matrix(returns)
    final = R[-1]
    report_missing([f"R[{len(R) - 1},{i}]" for i in np.flatnonzero(np.isnan(final))], missing,
                   "final average performance")
    return mean_of_terms(final, missing)


CURVE_MISSING_POLICIES = ("raise", "propagate", "omit", "drop")  # "drop" is an alias of "omit"


def average_incremental_performance_by_stage(returns: Any, *, missing: str = "propagate") -> np.ndarray:
    """``AIA_k = mean_{l <= k} AP_l`` for every stage. Shape ``(K,)``."""
    ap = average_performance_by_stage(returns, missing=missing)
    return np.array([mean_of_terms(ap[:k + 1], missing) for k in range(len(ap))])


def average_incremental_performance(returns: Any, *, missing: str = "propagate") -> float:
    """``AIA = mean_k AP_k`` over all stages: the average of the seen-task average return after every stage."""
    return float(average_incremental_performance_by_stage(returns, missing=missing)[-1])


def anytime_performance_curve(curve: LearningCurve, *, missing: str = "propagate") -> tuple[np.ndarray, np.ndarray]:
    """``(x_n, f(x_n))``: at each checkpoint taken during training, the mean return over the tasks seen so far
    (``0..training_task``). Checkpoints before any training (``training_task = -1``) are left out."""
    check_missing_policy(missing)
    rows = np.flatnonzero(curve.training_task >= 0)
    labels: list[str] = []
    y = np.full(len(rows), np.nan)
    for out, n in enumerate(rows):
        seen = curve.returns[n, :curve.training_task[n] + 1]
        labels += [f"checkpoint {n} task {i}" for i in np.flatnonzero(np.isnan(seen))]
        y[out] = mean_of_terms(seen, missing)
    report_missing(labels, missing, "anytime performance")
    return curve.interactions[rows], y


def anytime_performance_auc(curve: LearningCurve, *, normalized: bool = True, start: float = 0.0,
                            duplicates: str = "raise", missing: str = "propagate") -> float:
    """Koh et al.'s ``A_AUC``: right-endpoint sum of the seen-task mean return over interactions, from ``start``.

    ``normalized=True`` divides by ``x_last - start`` (mean anytime performance, in return units). Repeated
    interaction counts raise unless ``duplicates="mean"``.
    """
    x, y = anytime_performance_curve(curve, missing=missing)
    if not len(x):
        return undefined("Anytime performance AUC", "the curve has no checkpoint taken during training")
    x, y = _prepare_curve(x, y, duplicates, "omit" if missing == "omit" else "propagate")
    if start > x[0]:
        raise ValueError(f"start ({start:g}) lies after the first checkpoint ({x[0]:g}).")
    widths = np.diff(np.concatenate([[float(start)], x]))
    area = float(np.sum(y * widths))
    if not normalized:
        return area
    span = x[-1] - start
    return area / span if span > 0 else undefined("Normalised anytime performance AUC", "it spans no interactions")


def _prepare_curve(interactions: Any, values: Any, duplicates: str, missing: str) -> tuple[np.ndarray, np.ndarray]:
    x = np.asarray(interactions, dtype=float)
    y = np.asarray(values, dtype=float)
    if x.ndim != 1 or x.shape != y.shape:
        raise ValueError(f"interactions {x.shape} and values {y.shape} must be 1-D arrays of equal length.")
    if missing not in CURVE_MISSING_POLICIES:
        raise ValueError(f"missing must be one of {CURVE_MISSING_POLICIES} for learning curves; got {missing!r}.")
    if duplicates not in ("raise", "mean"):
        raise ValueError(f"duplicates must be 'raise' or 'mean'; got {duplicates!r}.")
    if not np.isfinite(x).all():
        raise ValueError("Interaction counts must be finite.")
    if np.isinf(y).any():
        raise ValueError("Curve values contain infinities.")
    if len(x) > 1 and np.any(np.diff(x) < 0):
        first = int(np.argmax(np.diff(x) < 0))
        raise ValueError(f"Interaction counts must be sorted (non-decreasing); they decrease after index {first} "
                         f"({x[first]:g} -> {x[first + 1]:g}). Sort the measurements or fix the counter.")
    gaps = np.isnan(y)
    if gaps.any():
        if missing == "raise":
            raise MissingEvaluationError(f"Learning curve has {int(gaps.sum())} missing measurements at interactions "
                                         f"{x[gaps][:5].tolist()}; pass missing='omit' to interpolate across them.")
        if missing == "propagate":
            warnings.warn(f"Learning curve has {int(gaps.sum())} missing measurements; returning NaN.",
                          MissingEvaluationWarning, stacklevel=3)
        else:
            warnings.warn(f"Dropping {int(gaps.sum())} missing curve measurements; the trapezoid interpolates "
                          "linearly across them (and the integration range shrinks if they sit at the ends).",
                          MissingEvaluationWarning, stacklevel=3)
            x, y = x[~gaps], y[~gaps]
    if len(x) > 1 and np.any(np.diff(x) == 0):
        if duplicates == "raise":
            repeated = np.unique(x[1:][np.diff(x) == 0])
            raise ValueError(f"Repeated interaction counts {repeated[:5].tolist()}; pass duplicates='mean' to average "
                             "repeated measurements.")
        ux, inverse = np.unique(x, return_inverse=True)
        y = np.bincount(inverse, weights=y) / np.bincount(inverse)
        x = ux
    return x, y


def learning_curve_auc(interactions: Any, values: Any, *, duplicates: str = "raise", missing: str = "raise") -> float:
    """Trapezoidal area under ``values`` over ``interactions`` (units: return x interactions).

    ``interactions`` must be non-decreasing. ``duplicates="raise"`` (default) rejects repeated counts; ``"mean"``
    averages the measurements taken at the same count. ``missing="raise"`` (default) rejects NaN measurements,
    ``"propagate"`` returns NaN with a warning, and ``"omit"`` (alias ``"drop"``) removes them, so the trapezoid
    interpolates across the gap. Fewer than two distinct counts: NaN with a warning.
    """
    x, y = _prepare_curve(interactions, values, duplicates, missing)
    if len(x) < 2:
        return undefined("Learning-curve AUC", "it needs measurements at two or more distinct interaction counts")
    return float(np.sum(0.5 * (y[1:] + y[:-1]) * np.diff(x)))


def normalized_learning_curve_auc(interactions: Any, values: Any, *, duplicates: str = "raise",
                                  missing: str = "raise") -> float:
    """``nAUC = AUC / (x_n - x_1)``: the mean height of the piecewise-linear curve (units of return)."""
    x, y = _prepare_curve(interactions, values, duplicates, missing)
    if len(x) < 2:
        return undefined("Normalised learning-curve AUC", "it needs measurements at two or more distinct interaction "
                         "counts")
    return float(np.sum(0.5 * (y[1:] + y[:-1]) * np.diff(x)) / (x[-1] - x[0]))


def task_learning_curve(curve: LearningCurve, task: int, *, window: str = "training") -> tuple[np.ndarray, np.ndarray]:
    """``(interactions, returns)`` of task ``task`` from a continual-evaluation curve.

    ``window="training"``: checkpoints taken while ``task`` itself is trained (the current-task learning curve).
    ``window="sequence"``: every checkpoint of the run (before, during and after the task's own training).
    """
    if not 0 <= task < curve.n_tasks:
        raise ValueError(f"task {task} out of range for {curve.n_tasks} tasks.")
    if window == "training":
        rows = curve.training_task == task
    elif window == "sequence":
        rows = np.ones(len(curve.interactions), dtype=bool)
    else:
        raise ValueError(f"window must be 'training' or 'sequence'; got {window!r}.")
    return curve.interactions[rows], curve.returns[rows, task]


def task_training_auc(curve: LearningCurve, *, normalizer=None, duplicates: str = "raise",
                      missing: str = "raise") -> np.ndarray:
    """Per task ``i``: nAUC of task ``i``'s return over its own training window (``window="training"``), optionally on
    normalised returns. NaN (with a warning) for tasks with fewer than two checkpoints in their window."""
    out = np.full(curve.n_tasks, np.nan)
    for i in range(curve.n_tasks):
        x, y = task_learning_curve(curve, i, window="training")
        if normalizer is not None:
            y = (y - normalizer.baseline[i]) / normalizer.scale[i]
        out[i] = normalized_learning_curve_auc(x, y, duplicates=duplicates, missing=missing)
    return out
