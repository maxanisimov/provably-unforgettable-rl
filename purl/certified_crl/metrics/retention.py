"""Performance-retention metrics against per-task minimum acceptable returns ``J_i^min`` (project-specific extension).

These metrics are not taken from the four reference papers. They measure what a certified retention method promises:
every previously learned task keeps at least its minimum acceptable return. All are empirical, computed from estimated
returns. A certificate is a separate quantity (``certification.py``).

Evaluated policies are rows of a ``(n, K)`` matrix with ``current_task[n]``, the task being trained (or just
finished) when the row was evaluated. The old tasks of row ``n`` are ``i < current_task[n]``. For the stage-boundary
matrix ``R`` (default ``current_task = range(K)``) row ``k`` is stage ``k`` and its old tasks are ``i < k``. For
intermediate checkpoints (a ``LearningCurve``) pass ``curve.returns`` and ``curve.training_task``.
``include_current=True`` adds ``i == current_task``. A task with a NaN threshold has no retention requirement.

* Violation ``V[n, i] = max(0, J_i^min - R[n, i])``. Per row: its maximum ``V_n^max = max_{i old} V[n, i]``, its mean
  over old tasks, and the number and fraction of old tasks with ``V[n, i] > tolerance``.
* Retention margin ``M[n, i] = R[n, i] - J_i^min``. Positive: the estimate is above the threshold. Per row: the
  minimum over old tasks.
* ``checkpoint_violation_rate``: the number of evaluated checkpoints with at least one violation, over the number of
  eligible evaluated checkpoints. A checkpoint is eligible when it has at least one old task with a threshold, so
  checkpoints before any task is old are excluded. The rate counts **evaluated checkpoints**. Optimizer updates
  between two evaluations are not observed, so it is not the fraction of updates that violate a threshold.
* ``worst_training_violation``: ``V^worst = max_n max_{i old} V[n, i]``, raw and normalised by per-task scales
  ``c_i > 0`` (``V / c_i``; with a ``ReturnNormalizer`` pass ``normalizer.scale``).

``tolerance`` (default 0) only affects counting. A violation counts when ``V > tolerance``. With exact returns in
floating point a tolerance such as 1e-9 avoids counting round-off.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

from .schemas import (
    as_performance_matrix,
    as_row_matrix,
    as_task_vector,
    check_missing_policy,
    max_of_terms,
    mean_of_terms,
    min_of_terms,
    report_missing,
    undefined,
)


def _setup(returns: Any, thresholds: Any, current_task: Any, include_current: bool):
    if current_task is None:
        R = as_performance_matrix(returns)
        cur = np.arange(len(R))
    else:
        cur = np.asarray(current_task)
        R = as_row_matrix(returns, None, "returns")
        if cur.shape != (len(R),):
            raise ValueError(f"current_task must have one entry per row of returns ({len(R)}); got {cur.shape}.")
        if not np.all(np.equal(np.mod(cur, 1), 0)):
            raise ValueError("current_task must hold integer task indices.")
        cur = cur.astype(np.int64)
    K = R.shape[1]
    thr = as_task_vector(thresholds, K, "thresholds")
    if len(cur) and (cur.min() < -1 or cur.max() >= K):
        raise ValueError(f"current_task must lie in [-1, {K - 1}].")
    tasks = np.arange(K)[None, :]
    old = tasks <= cur[:, None] if include_current else tasks < cur[:, None]
    if include_current:
        old &= cur[:, None] >= 0
    eligible = old & ~np.isnan(thr)[None, :]
    return R, thr, cur, eligible


def _missing_labels(R: np.ndarray, eligible: np.ndarray) -> list[str]:
    return [f"row {n} task {i}" for n, i in zip(*np.nonzero(eligible & np.isnan(R)))]


def threshold_violations(returns: Any, thresholds: Any, *, current_task: Any = None,
                         include_current: bool = False) -> np.ndarray:
    """``V[n, i] = max(0, J_i^min - R[n, i])`` on old tasks; NaN on ineligible entries and missing evaluations."""
    R, thr, _, eligible = _setup(returns, thresholds, current_task, include_current)
    return np.where(eligible, np.maximum(0.0, thr[None, :] - R), np.nan)


def retention_margins(returns: Any, thresholds: Any, *, current_task: Any = None,
                      include_current: bool = False) -> np.ndarray:
    """``M[n, i] = R[n, i] - J_i^min`` on old tasks; NaN on ineligible entries and missing evaluations."""
    R, thr, _, eligible = _setup(returns, thresholds, current_task, include_current)
    return np.where(eligible, R - thr[None, :], np.nan)


def _per_row(values: np.ndarray, eligible: np.ndarray, reducer, missing: str) -> np.ndarray:
    out = np.full(len(values), np.nan)
    for n in range(len(values)):
        if eligible[n].any():
            out[n] = reducer(values[n, eligible[n]], missing)
    return out


def maximum_threshold_violation(returns: Any, thresholds: Any, *, current_task: Any = None,
                                include_current: bool = False, missing: str = "propagate") -> np.ndarray:
    """``V_n^max = max_{i old} V[n, i]`` per row; NaN for rows without an old task (e.g. stage 0)."""
    R, thr, _, eligible = _setup(returns, thresholds, current_task, include_current)
    report_missing(_missing_labels(R, eligible), missing, "maximum threshold violation")
    V = np.where(eligible, np.maximum(0.0, thr[None, :] - R), np.nan)
    return _per_row(V, eligible, max_of_terms, missing)


def mean_threshold_violation(returns: Any, thresholds: Any, *, current_task: Any = None,
                             include_current: bool = False, missing: str = "propagate") -> np.ndarray:
    """Mean of ``V[n, i]`` over the old tasks of each row (violation-free tasks contribute 0)."""
    R, thr, _, eligible = _setup(returns, thresholds, current_task, include_current)
    report_missing(_missing_labels(R, eligible), missing, "mean threshold violation")
    V = np.where(eligible, np.maximum(0.0, thr[None, :] - R), np.nan)
    return _per_row(V, eligible, mean_of_terms, missing)


def minimum_retention_margin(returns: Any, thresholds: Any, *, current_task: Any = None,
                             include_current: bool = False, missing: str = "propagate") -> np.ndarray:
    """``min_{i old} M[n, i]`` per row; NaN for rows without an old task."""
    R, thr, _, eligible = _setup(returns, thresholds, current_task, include_current)
    report_missing(_missing_labels(R, eligible), missing, "minimum retention margin")
    return _per_row(R - thr[None, :], eligible, min_of_terms, missing)


@dataclass(frozen=True)
class ThresholdViolationCounts:
    """Per row: old tasks with ``V > tolerance`` (``n_violating``), old tasks evaluated (``n_evaluated``), old tasks
    with a threshold (``n_eligible``) and ``fraction`` = violating / eligible (NaN when an eligible evaluation is
    missing under ``missing="propagate"``; violating / evaluated under ``"omit"``; NaN without old tasks)."""

    n_violating: np.ndarray
    n_evaluated: np.ndarray
    n_eligible: np.ndarray
    fraction: np.ndarray


def threshold_violation_counts(returns: Any, thresholds: Any, *, current_task: Any = None,
                               include_current: bool = False, tolerance: float = 0.0,
                               missing: str = "propagate") -> ThresholdViolationCounts:
    """Number and fraction of old tasks violating their thresholds, per row."""
    R, thr, _, eligible = _setup(returns, thresholds, current_task, include_current)
    check_missing_policy(missing)
    report_missing(_missing_labels(R, eligible), missing, "threshold violation counts")
    evaluated = eligible & ~np.isnan(R)
    violating = evaluated & (thr[None, :] - R > tolerance)
    n_eligible, n_evaluated, n_violating = eligible.sum(1), evaluated.sum(1), violating.sum(1)
    denominator = n_evaluated if missing == "omit" else n_eligible
    fraction = np.full(len(R), np.nan)
    ok = denominator > 0
    if missing != "omit":
        ok &= n_evaluated == n_eligible
    fraction[ok] = n_violating[ok] / denominator[ok]
    return ThresholdViolationCounts(n_violating, n_evaluated, n_eligible, fraction)


@dataclass(frozen=True)
class CheckpointViolationRate:
    """``rate = n_violating / n_eligible`` over evaluated checkpoints (not optimizer updates).

    ``n_ambiguous`` counts eligible checkpoints with a missing old-task evaluation and no observed violation. Under
    ``missing="propagate"`` any ambiguous checkpoint makes ``rate`` NaN; under ``"omit"`` they count as compliant on
    the tasks that were evaluated.
    """

    n_violating: int
    n_eligible: int
    rate: float
    n_ambiguous: int
    unit: str = "evaluated checkpoints"

    @property
    def note(self) -> str:
        return (f"{self.n_violating} of {self.n_eligible} {self.unit} violate at least one retention threshold; "
                "optimizer updates between evaluations are not observed.")


def checkpoint_violation_rate(returns: Any, thresholds: Any, *, current_task: Any = None,
                              include_current: bool = False, tolerance: float = 0.0,
                              missing: str = "propagate") -> CheckpointViolationRate:
    """Fraction of eligible evaluated checkpoints with at least one old task below its threshold."""
    R, thr, _, eligible = _setup(returns, thresholds, current_task, include_current)
    check_missing_policy(missing)
    report_missing(_missing_labels(R, eligible), missing, "checkpoint violation rate")
    evaluated = eligible & ~np.isnan(R)
    violated = (evaluated & (thr[None, :] - R > tolerance)).any(1)
    row_eligible = eligible.any(1)
    ambiguous = row_eligible & ~violated & (evaluated.sum(1) < eligible.sum(1))
    if missing == "omit":
        row_eligible &= evaluated.any(1)
    n_eligible, n_violating = int(row_eligible.sum()), int((violated & row_eligible).sum())
    if n_eligible == 0:
        rate = undefined("Checkpoint violation rate", "no evaluated checkpoint has an old task with a threshold")
    elif missing == "propagate" and ambiguous.any():
        rate = float("nan")
    else:
        rate = n_violating / n_eligible
    return CheckpointViolationRate(n_violating, n_eligible, rate, int(ambiguous.sum()))


@dataclass(frozen=True)
class WorstViolation:
    """Largest violation over all rows and old tasks, raw and (if scales were given) normalised, with locations
    ``(row, task)``. The two maxima may sit at different entries."""

    value: float
    row: int | None
    task: int | None
    normalized_value: float | None = None
    normalized_row: int | None = None
    normalized_task: int | None = None


def _argmax_entry(V: np.ndarray) -> tuple[float, int | None, int | None]:
    if not np.isfinite(V).any():
        return float("nan"), None, None
    n, i = np.unravel_index(int(np.nanargmax(V)), V.shape)
    return float(V[n, i]), int(n), int(i)


def worst_training_violation(returns: Any, thresholds: Any, *, current_task: Any = None, scales: Any = None,
                             include_current: bool = False, missing: str = "propagate") -> WorstViolation:
    """``V^worst = max_n max_{i old} V[n, i]``; with ``scales`` (``c_i > 0``) also ``max V[n, i] / c_i``."""
    R, thr, _, eligible = _setup(returns, thresholds, current_task, include_current)
    check_missing_policy(missing)
    labels = _missing_labels(R, eligible)
    report_missing(labels, missing, "worst training violation")
    if not eligible.any():
        undefined("Worst training violation", "no row has an old task with a threshold")
        return WorstViolation(float("nan"), None, None)
    V = np.where(eligible, np.maximum(0.0, thr[None, :] - R), np.nan)
    unknown = bool(labels) and missing == "propagate"
    value, row, task = (float("nan"), None, None) if unknown else _argmax_entry(V)
    if scales is None:
        return WorstViolation(value, row, task)
    c = as_task_vector(scales, R.shape[1], "scales")
    if np.any(c[~np.isnan(c)] <= 0):
        raise ValueError("Normalisation scales must be positive.")
    nvalue, nrow, ntask = (float("nan"), None, None) if unknown else _argmax_entry(V / c[None, :])
    return WorstViolation(value, row, task, nvalue, nrow, ntask)


def thresholds_relative_to_learned(returns: Any, fraction: float, *, floor: Any = 0.0,
                                   missing: str = "raise") -> np.ndarray:
    """``J_i^min = floor_i + fraction * (R[i, i] - floor_i)`` from a run's own just-learned returns (project-specific).

    This is the certified method's retention target (``worst + rho * (J - worst)``, with ``floor`` = the worst
    possible return). Thresholds derived from each run's own diagonal differ between runs and methods. For comparisons
    across methods, prefer fixed, method-independent thresholds per task.

    A missing ``R[i, i]`` would make task ``i``'s threshold NaN, which means "no requirement". So it raises by default
    (``missing="raise"``). ``missing="omit"`` accepts it, with a warning; ``"propagate"`` is not available, because a
    NaN threshold cannot propagate.
    """
    R = as_performance_matrix(returns)
    K = len(R)
    f = np.broadcast_to(np.asarray(floor, dtype=float), (K,))
    if fraction < 0:
        raise ValueError("fraction must be non-negative.")
    if missing not in ("raise", "omit"):
        raise ValueError("missing must be 'raise' or 'omit' for derived thresholds.")
    report_missing([f"R[{i},{i}]" for i in np.flatnonzero(np.isnan(np.diag(R)))], missing,
                   "thresholds relative to the learned returns")
    return f + float(fraction) * (np.diag(R) - f)
