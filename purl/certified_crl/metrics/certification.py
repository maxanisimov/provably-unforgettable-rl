"""Certificate-quality metrics for methods that certify lower bounds on returns (project-specific extension).

``L[k, i]`` (``lower_bounds``) is the certified lower bound on task ``i``'s return at stage ``k``. NaN marks entries
where nothing is certified. For the certified PPO-PGD runs it is the guarantee of task ``i`` for every ``k >= i``.

* Certificate gap ``G[k, i] = R[k, i] - L[k, i]``: how far the estimated return sits above its certified bound. When
  ``R`` is a Monte Carlo estimate a small negative gap can be sampling error. It is not proof that the certificate is
  invalid; ``certificate_coverage_audit`` tests that properly.
* Normalised gap ``G[k, i] / c_i`` with an explicit, documented task scale ``c_i > 0``.
* Certification success rate: successful attempts over attempted certifications, with a breakdown by outcome
  (``schemas.CERTIFICATION_OUTCOMES``). ``not_attempted`` is excluded from the denominator.
* Coverage audit: compares each certified bound with an independently computed return of the same policy. ``R`` is
  computed on the true model in the small benchmarks. A record is kept wherever ``J_i(pi) < L[k, i]``. For Monte Carlo
  estimates (unknown MDPs) a shortfall is reported as statistically significant only when a one-sided upper confidence
  bound on the return is still below the certified bound.

A certified bound, an empirical confidence interval and the confidence level of an MDP uncertainty set are different
quantities. The bound holds with probability ``lower_bound_confidence`` over the data that built the uncertainty set.
Bootstrap intervals (``statistics.py``) describe variation over training runs and are never certificates.
"""

from __future__ import annotations

import math
import warnings
from collections import Counter
from collections.abc import Iterable
from dataclasses import dataclass, field
from typing import Any

import numpy as np
from scipy import stats

from .schemas import (
    CERTIFICATION_OUTCOMES,
    SUCCESS_OUTCOMES,
    CertificationAttempt,
    UndefinedMetricWarning,
    as_performance_matrix,
    as_task_vector,
)


def _eligible(K: int, previous_only: bool) -> np.ndarray:
    stage, task = np.indices((K, K))
    return task < stage if previous_only else task <= stage


def certificate_gaps(returns: Any, lower_bounds: Any, *, previous_only: bool = True) -> np.ndarray:
    """``G[k, i] = R[k, i] - L[k, i]`` where both exist; NaN elsewhere.

    ``previous_only=True`` (default) keeps old tasks ``i < k``; ``False`` also keeps ``i == k`` (the gap right after
    task ``k`` is certified).
    """
    R = as_performance_matrix(returns)
    L = as_performance_matrix(lower_bounds, "lower_bounds")
    if L.shape != R.shape:
        raise ValueError(f"lower_bounds {L.shape} must match returns {R.shape}.")
    return np.where(_eligible(len(R), previous_only), R - L, np.nan)


def normalized_certificate_gaps(returns: Any, lower_bounds: Any, scales: Any, *,
                                previous_only: bool = True) -> np.ndarray:
    """``G[k, i] / c_i`` with documented per-task return scales ``c_i > 0`` (e.g. ``ReturnNormalizer.scale``)."""
    G = certificate_gaps(returns, lower_bounds, previous_only=previous_only)
    c = as_task_vector(scales, G.shape[1], "scales")
    if np.any(~(c > 0)):
        raise ValueError("Certificate-gap scales must be positive and finite.")
    return G / c[None, :]


@dataclass(frozen=True)
class CertificateGapSummary:
    """Mean, maximum and minimum over the available gaps, the per-task mean, and the number of negative gaps."""

    mean: float
    max: float
    min: float
    per_task_mean: np.ndarray
    n_entries: int
    n_negative: int


def summarize_certificate_gaps(gaps: Any) -> CertificateGapSummary:
    """Summary of a gap matrix from ``certificate_gaps`` (NaNs are entries without a bound and are skipped)."""
    G = np.asarray(gaps, dtype=float)
    finite = G[~np.isnan(G)]
    K = G.shape[1]
    per_task = np.full(K, np.nan)
    for i in range(K):
        column = G[:, i][~np.isnan(G[:, i])]
        if column.size:
            per_task[i] = column.mean()
    if not finite.size:
        warnings.warn("No certified entries to summarise; the gap summary is NaN.", UndefinedMetricWarning,
                      stacklevel=2)
        return CertificateGapSummary(float("nan"), float("nan"), float("nan"), per_task, 0, 0)
    return CertificateGapSummary(float(finite.mean()), float(finite.max()), float(finite.min()), per_task,
                                 int(finite.size), int((finite < 0).sum()))


@dataclass(frozen=True)
class CertificationSummary:
    """``rate = n_success / n_attempted``; ``counts`` maps every outcome (including ``not_attempted``) to its count."""

    n_attempted: int
    n_success: int
    rate: float
    counts: dict


def certification_success_rate(attempts: Iterable[CertificationAttempt], *,
                               success_outcomes: Iterable[str] = SUCCESS_OUTCOMES) -> CertificationSummary:
    """Successful over attempted certifications. Empty (or all ``not_attempted``): NaN with a warning.

    By default a point-only certificate (``certified_point_region``) counts as a success, since the bound is valid, but
    it appears separately in ``counts``. Pass ``success_outcomes`` without it to count it as a failure.
    """
    success_outcomes = frozenset(success_outcomes)
    unknown = success_outcomes - set(CERTIFICATION_OUTCOMES)
    if unknown:
        raise ValueError(f"Unknown outcomes {sorted(unknown)}.")
    if "not_attempted" in success_outcomes:
        raise ValueError("'not_attempted' is excluded from the denominator and cannot count as a success.")
    counts = Counter(a.outcome for a in attempts)
    n_attempted = sum(n for outcome, n in counts.items() if outcome != "not_attempted")
    n_success = sum(n for outcome, n in counts.items() if outcome in success_outcomes)
    if n_attempted == 0:
        warnings.warn("Certification success rate is undefined: no certification was attempted. Returning NaN.",
                      UndefinedMetricWarning, stacklevel=2)
        rate = float("nan")
    else:
        rate = n_success / n_attempted
    return CertificationSummary(n_attempted, n_success, rate, {k: counts.get(k, 0) for k in CERTIFICATION_OUTCOMES})


@dataclass(frozen=True)
class CoverageRecord:
    """One certified entry whose estimated return lies below its bound."""

    stage: int
    task: int
    value: float
    lower_bound: float
    shortfall: float
    upper_confidence_bound: float | None
    significant: bool


@dataclass(frozen=True)
class CoverageAudit:
    """``n_checked`` certified entries compared; ``below`` lists those with ``value < lower bound``. ``n_significant``
    counts shortfalls that remain after the confidence correction (all of them for exact values)."""

    kind: str
    method: str
    confidence: float | None
    n_checked: int
    below: list = field(default_factory=list)

    @property
    def n_below(self) -> int:
        return len(self.below)

    @property
    def n_significant(self) -> int:
        return sum(r.significant for r in self.below)


def certificate_coverage_audit(values: Any, lower_bounds: Any, *, kind: str = "exact", standard_errors: Any = None,
                               episodes: Any = None, return_range: tuple[float, float] | None = None,
                               confidence: float = 0.95, tolerance: float = 1e-9) -> CoverageAudit:
    """Check certified bounds ``L[k, i]`` against independently evaluated returns ``values[k, i]``.

    ``kind="exact"``: ``values`` are exact expected returns (true model). An entry is below when
    ``value < L - tolerance``, and every such entry is significant.

    ``kind="monte_carlo"``: ``values`` are per-policy Monte Carlo means. An entry is below when ``value < L``; it is
    significant when a one-sided ``confidence`` upper bound on the expected return is still below ``L``. That bound is
    Hoeffding's when ``return_range`` and ``episodes`` (scalar or per entry) are given, which holds in finite samples.
    Otherwise it is the normal approximation ``value + z * se`` from ``standard_errors``, which is asymptotic only.
    No multiple-comparison correction is applied.
    """
    V = as_performance_matrix(values, "values")
    L = as_performance_matrix(lower_bounds, "lower_bounds")
    if L.shape != V.shape:
        raise ValueError(f"lower_bounds {L.shape} must match values {V.shape}.")
    checked = ~np.isnan(L) & ~np.isnan(V)
    alpha = 1.0 - confidence
    if kind == "exact":
        method, ucb = "exact comparison", None
    elif kind == "monte_carlo":
        if not 0.0 < confidence < 1.0:
            raise ValueError("confidence must lie in (0, 1).")
        if return_range is not None and episodes is not None:
            lo, hi = map(float, return_range)
            n = np.broadcast_to(np.asarray(episodes, dtype=float), V.shape)
            ucb = V + (hi - lo) * np.sqrt(math.log(1.0 / alpha) / (2.0 * n))
            method = "Hoeffding one-sided upper bound (finite-sample, known return range)"
        elif standard_errors is not None:
            se = as_performance_matrix(standard_errors, "standard_errors")
            ucb = V + stats.norm.ppf(confidence) * se
            method = "normal-approximation one-sided upper bound (asymptotic)"
        else:
            raise ValueError("Monte Carlo audits need return_range and episodes (Hoeffding) or standard_errors.")
    else:
        raise ValueError(f"kind must be 'exact' or 'monte_carlo'; got {kind!r}.")
    below = []
    for k, i in zip(*np.nonzero(checked)):
        value, bound = float(V[k, i]), float(L[k, i])
        if kind == "exact":
            if value < bound - tolerance:
                below.append(CoverageRecord(int(k), int(i), value, bound, bound - value, None, True))
        elif value < bound:
            u = float(ucb[k, i])
            below.append(CoverageRecord(int(k), int(i), value, bound, bound - value, u, u < bound))
    return CoverageAudit(kind, method, None if kind == "exact" else confidence, int(checked.sum()), below)
