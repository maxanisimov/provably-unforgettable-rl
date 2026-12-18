"""Forgetting: peak-based average forgetting (Chaudhry et al. 2018) and isolated forgetting (Powers et al. 2022).

Peak-based forgetting of task ``i < k`` at stage ``k`` (zero-based) is ``f_{k,i} = max_{l in W} R[l, i] - R[k, i]``.
The peak is taken only over evaluations after task ``i`` was first learned (``l >= i``), never over the untrained
stages ``l < i``. Two windows ``W`` are available:

* ``peak="through_current"`` (default; the definition specified for this project): ``W = {i, ..., k}``. The current
  stage is part of the window, so ``f_{k,i} >= 0``: improvement on an old task counts as zero forgetting. This equals
  ``max(0, f)`` with ``f`` the ``before_current`` value below.
* ``peak="before_current"``: ``W = {i, ..., k-1}``. Chaudhry et al. (2018, eq. 3) write
  ``f_j^k = max_{l in {1..k-1}} a_{l,j} - a_{k,j}``, whose window also contains the stages before task ``j`` was
  trained. Those evaluations are zero in their class-incremental setting but can be large here (pre-training
  evaluations), so the window is restricted to ``l >= i``. The value can be negative (positive backward transfer).
  ``continual_baselines_report.py`` reports this variant as ``forgetting``.

Average forgetting at stage ``k >= 1`` is ``AF_k = (1/k) sum_{i<k} f_{k,i}`` (the plan's ``1/(k-1)`` with one-based
``k``); ``AF = AF_{K-1}``. It is undefined (NaN with a warning) at stage 0 and for single-task sequences.

Kessler et al. (2023, eq. B.2) instead average the diagonal difference ``R[i, i] - R[K-1, i]`` over all ``K`` tasks
(the last contributes 0), which is ``-(K-1)/K * BWT`` (``transfer.backward_transfer``); it is not a separate function.

Isolated forgetting (Powers et al. 2022, CORA, eq. 4) isolates the effect of training on task ``j`` on an earlier task
``i < j``::

    F_{i,j} = (r_{i,j-1,end} - r_{i,j,end}) / |r_{i,all,max}|

``r_{i,j,end}`` is the return on task ``i`` at the end of training task ``j`` (our ``R[j, i]``) and ``r_{i,all,max}``
the maximum return on task ``i`` over every evaluation of the run (CORA eq. 3: all timesteps of the sequence, including
those before task ``i`` is trained). ``r_{i,all,max}`` therefore needs the continual-evaluation curve
(``LearningCurve``); the stage-boundary matrix alone only bounds it from below. CORA's summary averages ``F_{i,j}``
over all pairs ``i < j`` (its tables additionally multiply by 10 for readability, Appendix E). CORA uses undiscounted
returns, smooths Monte Carlo curves with a moving average (``LearningCurve.smoothed``) and evaluates one cycle of the
task sequence. Matrices here are indexed ``[stage j, task i]`` like ``R``; CORA's diagnostic tables are the transpose.
"""

from __future__ import annotations

import warnings
from typing import Any

import numpy as np

from .schemas import (
    LearningCurve,
    MissingEvaluationWarning,
    UndefinedMetricWarning,
    as_performance_matrix,
    as_task_vector,
    check_missing_policy,
    mean_of_terms,
    report_missing,
    undefined,
)

PEAK_WINDOWS = ("through_current", "before_current")


def _forgetting_row(R: np.ndarray, k: int, peak: str, omit: bool) -> tuple[np.ndarray, list[str]]:
    """Forgetting of every task i < k at stage k, and the labels of the missing evaluations it needed."""
    if peak not in PEAK_WINDOWS:
        raise ValueError(f"peak must be one of {PEAK_WINDOWS}; got {peak!r}.")
    terms = np.full(k, np.nan)
    labels: list[str] = []
    for i in range(k):
        last = k + 1 if peak == "through_current" else k
        window = R[i:last, i]
        holes = [f"R[{l},{i}]" for l, v in zip(range(i, last), window) if np.isnan(v)]
        if np.isnan(R[k, i]):
            labels += holes + ([f"R[{k},{i}]"] if f"R[{k},{i}]" not in holes else [])
            continue
        labels += holes
        if holes and (not omit or np.isnan(window).all()):
            continue
        terms[i] = np.nanmax(window) - R[k, i]
    return terms, labels


def forgetting_matrix(returns: Any, *, peak: str = "through_current", missing: str = "propagate") -> np.ndarray:
    """``F[k, i]`` = forgetting of task ``i`` at stage ``k`` for ``i < k``; NaN elsewhere. Shape ``(K, K)``.

    Row ``k`` is the forgetting profile after stage ``k`` (a forgetting curve over stages per column).
    """
    R = as_performance_matrix(returns)
    check_missing_policy(missing)
    F = np.full(R.shape, np.nan)
    labels: list[str] = []
    for k in range(1, len(R)):
        F[k, :k], row_labels = _forgetting_row(R, k, peak, missing == "omit")
        labels += row_labels
    report_missing(sorted(set(labels)), missing, "forgetting")
    return F


def forgetting_by_task(returns: Any, *, stage: int | None = None, peak: str = "through_current",
                       missing: str = "propagate") -> np.ndarray:
    """Forgetting of every task at ``stage`` (default: the final stage). Shape ``(K,)``; NaN for tasks ``i >= stage``,
    which are not yet old tasks."""
    R = as_performance_matrix(returns)
    check_missing_policy(missing)
    K = len(R)
    k = K - 1 if stage is None else int(stage)
    if not 0 <= k < K:
        raise ValueError(f"stage {k} out of range for {K} stages.")
    out = np.full(K, np.nan)
    out[:k], labels = _forgetting_row(R, k, peak, missing == "omit")
    report_missing(sorted(set(labels)), missing, f"forgetting at stage {k}")
    return out


def average_forgetting(returns: Any, *, stage: int | None = None, peak: str = "through_current",
                       missing: str = "propagate") -> float:
    """``AF_k = mean_{i<k} f_{k,i}`` at ``stage`` (default: final, giving ``AF``). NaN with a warning at stage 0."""
    R = as_performance_matrix(returns)
    check_missing_policy(missing)
    K = len(R)
    k = K - 1 if stage is None else int(stage)
    if not 0 <= k < K:
        raise ValueError(f"stage {k} out of range for {K} stages.")
    if k == 0:
        return undefined("Average forgetting", "there is no earlier task at stage 0 (single-task sequences have none)")
    terms, labels = _forgetting_row(R, k, peak, missing == "omit")
    report_missing(sorted(set(labels)), missing, f"average forgetting at stage {k}")
    return mean_of_terms(terms, missing)


def average_forgetting_by_stage(returns: Any, *, peak: str = "through_current", missing: str = "propagate") -> np.ndarray:
    """``AF_k`` for every stage. Shape ``(K,)``; entry 0 is NaN by definition (no earlier task), without a warning."""
    F = forgetting_matrix(returns, peak=peak, missing=missing)
    out = np.full(len(F), np.nan)
    for k in range(1, len(F)):
        out[k] = mean_of_terms(F[k, :k], missing)
    return out


def run_maximum_returns(curve: LearningCurve, *, returns: Any = None, initial_returns: Any = None) -> np.ndarray:
    """CORA's ``r_{i,all,max}``: the maximum return on each task over every evaluation of the run. Shape ``(K,)``.

    The maximum runs over the continual-evaluation ``curve`` plus, when given, the stage-boundary matrix ``returns``
    (all entries, including evaluations before a task is trained) and the pre-training ``initial_returns``: all of them
    are evaluations at timesteps of the run. Pass a smoothed curve (and a matrix built from it) to follow CORA exactly
    for Monte Carlo evaluations.
    """
    K = curve.n_tasks
    blocks = [curve.returns]
    if returns is not None:
        R = as_performance_matrix(returns)
        if len(R) != K:
            raise ValueError(f"returns has {len(R)} tasks; the curve has {K}.")
        blocks.append(R)
    if initial_returns is not None:
        blocks.append(as_task_vector(initial_returns, K, "initial_returns")[None, :])
    stacked = np.vstack(blocks)
    if np.isnan(curve.returns).any():
        warnings.warn("run_maximum_returns: the curve has missing evaluations; r_max is the maximum over the available "
                      "ones and may underestimate CORA's.", MissingEvaluationWarning, stacklevel=2)
    out = np.full(K, np.nan)
    for i in range(K):
        column = stacked[:, i]
        if np.isfinite(column).any():
            out[i] = np.nanmax(column)
    return out


def _normaliser(run_max_returns: Any, K: int, metric: str) -> np.ndarray:
    scale = np.abs(as_task_vector(run_max_returns, K, "run_max_returns"))
    bad = np.flatnonzero((scale == 0) | np.isnan(scale))
    if bad.size:
        warnings.warn(f"{metric}: |r_max| is zero or missing for tasks {bad.tolist()}; their entries are NaN.",
                      UndefinedMetricWarning, stacklevel=3)
        scale = scale.copy()
        scale[bad] = np.nan
    return scale


def isolated_forgetting(returns: Any, run_max_returns: Any, *, missing: str = "propagate") -> np.ndarray:
    """CORA isolated forgetting ``F[j, i] = (R[j-1, i] - R[j, i]) / |r_max_i|`` for ``i < j``; NaN elsewhere.

    ``run_max_returns`` is ``r_{i,all,max}`` from ``run_maximum_returns``. Positive entries: training task ``j`` made
    task ``i`` worse; negative: backward transfer.
    """
    R = as_performance_matrix(returns)
    check_missing_policy(missing)
    K = len(R)
    scale = _normaliser(run_max_returns, K, "Isolated forgetting")
    F = np.full((K, K), np.nan)
    labels = []
    for j in range(1, K):
        for i in range(j):
            labels += [f"R[{s},{i}]" for s in (j - 1, j) if np.isnan(R[s, i])]
            F[j, i] = (R[j - 1, i] - R[j, i]) / scale[i]
    report_missing(sorted(set(labels)), missing, "isolated forgetting")
    return F


def average_isolated_forgetting(returns: Any, run_max_returns: Any, *, missing: str = "propagate",
                                scale: float = 1.0) -> float:
    """Mean of ``F[j, i]`` over all pairs ``i < j`` (CORA's summary statistic), times ``scale`` (CORA tables: 10)."""
    R = as_performance_matrix(returns)
    if len(R) < 2:
        return undefined("Isolated forgetting", "it needs at least two tasks")
    F = isolated_forgetting(R, run_max_returns, missing=missing)
    return scale * mean_of_terms(F[np.tril_indices(len(R), -1)], missing)
