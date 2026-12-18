"""Statistical uncertainty: across independently trained runs, and within one policy's Monte Carlo evaluation.

Two sources of variation are kept apart:

* **Across training runs (seeds).** ``mean_std_se`` (mean, standard deviation with ddof = 1, standard error) and
  ``bootstrap_metric_ci`` (bootstrap over complete runs). Every resample draws whole runs with replacement. Values of
  different tasks or stages of one run are never resampled independently. ``paired_bootstrap_difference_ci``
  compares two methods on matched seeds by resampling the per-seed differences.
* **Within one policy's evaluation (episodes).** ``monte_carlo_return_ci`` gives a confidence interval for one policy's
  expected return from its sampled episodes. ``summarize_episode_returns`` turns raw episode returns of shape
  ``(n_seeds, n_stages, n_tasks, n_episodes)`` into per-policy means and their Monte Carlo standard errors.

Bootstrap intervals are empirical statements about the training procedure's variability. They are not certified
lower bounds on any policy's return, and they are not the confidence level of an MDP uncertainty set
(``certification.py``). With few seeds (e.g. 10) percentile intervals tend to under-cover; BCa corrects bias and
skew to first order.
"""

from __future__ import annotations

import math
import warnings
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
from scipy import special, stats

from .schemas import UndefinedMetricWarning

EMPIRICAL_INTERVAL = "empirical bootstrap interval over independently trained runs (not a certificate)"


@dataclass(frozen=True)
class SeedStatistics:
    """Across-seed mean, standard deviation (ddof = 1), standard error and number of finite values ``n``."""

    mean: Any
    std: Any
    se: Any
    n: Any


def mean_std_se(values: Any, *, axis: int = 0, nan_policy: str = "omit") -> SeedStatistics:
    """Mean, std (ddof = 1) and standard error over independent runs along ``axis``.

    ``nan_policy="omit"`` (default) drops runs where the value is NaN (undefined in that run) and reports the
    remaining count ``n``. ``"raise"`` rejects NaNs. Fewer than two values: std and se are NaN, with a warning.
    """
    x = np.asarray(values, dtype=float)
    nan = np.isnan(x)
    if nan_policy == "raise" and nan.any():
        raise ValueError("values contain NaN; drop undefined runs explicitly or use nan_policy='omit'.")
    if nan_policy not in ("omit", "raise"):
        raise ValueError(f"nan_policy must be 'omit' or 'raise'; got {nan_policy!r}.")
    n = (~nan).sum(axis=axis)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        mean = np.nanmean(x, axis=axis)
        std = np.nanstd(x, axis=axis, ddof=1)
    std = np.where(n >= 2, std, np.nan)
    if np.any(n < 2):
        warnings.warn("Fewer than two independent runs for some values: their std and standard error are NaN.",
                      UndefinedMetricWarning, stacklevel=2)
    se = std / np.sqrt(np.maximum(n, 1))
    if np.ndim(mean) == 0:
        return SeedStatistics(float(mean), float(std), float(se), int(n))
    return SeedStatistics(mean, std, se, n)


@dataclass(frozen=True)
class BootstrapCI:
    """Bootstrap confidence interval of ``statistic`` over independently trained runs."""

    estimate: Any
    low: Any
    high: Any
    confidence: float
    method: str
    n_runs: int
    n_resamples: int
    interval_kind: str = EMPIRICAL_INTERVAL


def _mean0(x: np.ndarray) -> Any:
    return x.mean(axis=0)


def bootstrap_metric_ci(run_values: Any, *, statistic: Callable[[np.ndarray], Any] | None = None,
                        n_resamples: int = 10_000, confidence: float = 0.95, method: str = "percentile",
                        seed: int = 0) -> BootstrapCI:
    """Bootstrap CI that resamples complete independent runs.

    ``run_values`` has the runs on axis 0: per-run metric values ``(n_runs,)``, or whole per-run arrays such as return
    matrices ``(n_runs, K, K)``. ``statistic`` maps a resampled ``(n_runs, ...)`` array to the reported quantity
    (default: the mean over runs). It may compute a metric of the mean matrix, since each resample keeps every run
    intact. ``method``: ``"percentile"`` (any shape) or ``"bca"`` (scalar statistics). With the default statistic NaN
    inputs are rejected: drop runs where the metric is undefined first and report how many. A custom statistic receives
    NaNs as they are (e.g. unevaluated entries of return matrices) and must handle them. Fewer than two runs: NaN bounds
    with a warning.
    """
    X = np.asarray(run_values, dtype=float)
    if X.ndim == 0:
        raise ValueError("run_values needs a leading axis of independent runs.")
    if statistic is None and np.isnan(X).any():
        raise ValueError("run_values contains NaN; drop runs where the metric is undefined before bootstrapping.")
    if not 0.0 < confidence < 1.0:
        raise ValueError("confidence must lie in (0, 1).")
    if method not in ("percentile", "bca"):
        raise ValueError(f"method must be 'percentile' or 'bca'; got {method!r}.")
    stat = _mean0 if statistic is None else statistic
    n = len(X)
    estimate = np.asarray(stat(X), dtype=float) if n else np.asarray(np.nan)
    if n < 2:
        warnings.warn(f"Bootstrap CI needs at least two independent runs; got {n}. Returning NaN bounds.",
                      UndefinedMetricWarning, stacklevel=2)
        nan = np.full(estimate.shape, np.nan)
        return BootstrapCI(_scalar(estimate), _scalar(nan), _scalar(nan), confidence, method, n, 0)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(int(n_resamples), n))
    if statistic is None:
        boot = X[idx].mean(axis=1)
    else:
        boot = np.stack([np.asarray(stat(X[i]), dtype=float) for i in idx])
    alpha = 1.0 - confidence
    levels = np.array([alpha / 2, 1 - alpha / 2])
    if method == "bca":
        if estimate.ndim:
            raise ValueError("method='bca' supports scalar statistics only; use 'percentile' for arrays.")
        levels = _bca_levels(X, stat, boot, float(estimate), levels)
    low, high = np.quantile(boot, levels, axis=0)
    return BootstrapCI(_scalar(estimate), _scalar(np.asarray(low)), _scalar(np.asarray(high)), confidence, method, n,
                       int(n_resamples))


def _bca_levels(X: np.ndarray, stat, boot: np.ndarray, estimate: float, levels: np.ndarray) -> np.ndarray:
    """Bias-corrected and accelerated quantile levels (Efron & Tibshirani 1993, ch. 14); percentile levels when the
    bootstrap distribution is degenerate. The bias correction uses the mid-rank of the estimate among the resamples
    (ties count one half), as scipy.stats.bootstrap does; discrete metrics (rates, counts) produce many ties."""
    below = float((np.sum(boot < estimate) + np.sum(boot <= estimate)) / (2 * len(boot)))
    if below in (0.0, 1.0) or np.ptp(boot) == 0:
        warnings.warn("BCa is degenerate for this bootstrap distribution (no spread or all resamples on one side "
                      "of the estimate); using percentile levels.", UndefinedMetricWarning, stacklevel=3)
        return levels
    z0 = special.ndtri(below)
    jack = np.array([float(stat(np.delete(X, i, axis=0))) for i in range(len(X))])
    d = jack.mean() - jack
    denominator = 6.0 * float(np.sum(d ** 2)) ** 1.5
    a = float(np.sum(d ** 3)) / denominator if denominator > 0 else 0.0
    z = special.ndtri(levels)
    return special.ndtr(z0 + (z0 + z) / (1 - a * (z0 + z)))


def _scalar(x: np.ndarray) -> Any:
    x = np.asarray(x, dtype=float)
    return float(x) if x.ndim == 0 else x


@dataclass(frozen=True)
class PairedComparison:
    """Method A minus method B on matched seeds: per-seed differences, their mean and a bootstrap CI over seeds."""

    seeds: tuple
    differences: np.ndarray
    mean_difference: float
    ci: BootstrapCI


def paired_bootstrap_difference_ci(values_a: Any, values_b: Any, *, seeds_a: Sequence[int], seeds_b: Sequence[int],
                                   allow_unmatched: bool = False, **bootstrap_kwargs) -> PairedComparison:
    """Bootstrap CI of ``mean_s (a_s - b_s)`` over seeds ``s`` run by both methods (resampling seeds, so pairs stay
    together). Mismatched seed sets raise unless ``allow_unmatched=True`` (then the intersection is used, with a
    warning). Duplicate seeds raise."""
    a = np.asarray(values_a, dtype=float)
    b = np.asarray(values_b, dtype=float)
    if len(a) != len(seeds_a) or len(b) != len(seeds_b):
        raise ValueError("Each value needs exactly one seed.")
    if len(set(seeds_a)) != len(seeds_a) or len(set(seeds_b)) != len(seeds_b):
        raise ValueError("Duplicate seeds: each seed must identify one independent run.")
    common = sorted(set(seeds_a) & set(seeds_b))
    if set(seeds_a) != set(seeds_b):
        if not allow_unmatched:
            raise ValueError(f"Seed sets differ (only in A: {sorted(set(seeds_a) - set(seeds_b))}, only in B: "
                             f"{sorted(set(seeds_b) - set(seeds_a))}); a paired comparison needs matched seeds.")
        warnings.warn(f"Using the {len(common)} seeds run by both methods.", UndefinedMetricWarning, stacklevel=2)
    pos_a = {s: n for n, s in enumerate(seeds_a)}
    pos_b = {s: n for n, s in enumerate(seeds_b)}
    diff = np.array([a[pos_a[s]] - b[pos_b[s]] for s in common])
    if np.isnan(diff).any():
        raise ValueError("A matched seed has an undefined value; drop it explicitly.")
    ci = bootstrap_metric_ci(diff, **bootstrap_kwargs)
    return PairedComparison(tuple(common), diff, float(diff.mean()) if diff.size else float("nan"), ci)


@dataclass(frozen=True)
class MonteCarloCI:
    """Two-sided confidence interval for one policy's expected return from ``n`` sampled episodes.

    ``finite_sample`` is True for Hoeffding and empirical-Bernstein intervals, which hold for every ``n`` given the
    return range, and False for the normal approximation, which is asymptotic only.
    """

    mean: float
    low: float
    high: float
    n: int
    confidence: float
    method: str
    finite_sample: bool


def monte_carlo_return_ci(episode_returns: Any, *, confidence: float = 0.95,
                          return_range: tuple[float, float] | None = None,
                          method: str = "hoeffding") -> MonteCarloCI:
    """Confidence interval for the expected return of one policy from its i.i.d. episode returns.

    * ``"hoeffding"``: ``mean +- (b - a) sqrt(ln(2/alpha) / (2n))``; needs ``return_range = (a, b)``.
    * ``"empirical_bernstein"``: Maurer & Pontil (2009, Thm. 4) on each side at level ``alpha/2``:
      ``mean +- [sqrt(2 V ln(4/alpha) / n) + 7 (b - a) ln(4/alpha) / (3 (n - 1))]``, ``V`` the sample variance
      (ddof = 1); needs ``return_range`` and ``n >= 2``. Tighter than Hoeffding when the variance is small.
    * ``"normal"``: ``mean +- z sd / sqrt(n)``; asymptotic, no range needed.

    Finite-sample intervals are intersected with ``return_range`` (the expectation lies in it). Returns outside the
    stated range raise, since the range would then be wrong.
    """
    x = np.asarray(episode_returns, dtype=float).ravel()
    x = x[~np.isnan(x)]
    n = int(x.size)
    if not 0.0 < confidence < 1.0:
        raise ValueError("confidence must lie in (0, 1).")
    alpha = 1.0 - confidence
    if n == 0:
        warnings.warn("No episodes: the Monte Carlo CI is undefined.", UndefinedMetricWarning, stacklevel=2)
        return MonteCarloCI(float("nan"), float("nan"), float("nan"), 0, confidence, method, method != "normal")
    mean = float(x.mean())
    if method == "normal":
        if n < 2:
            warnings.warn("The normal CI needs two episodes.", UndefinedMetricWarning, stacklevel=2)
            return MonteCarloCI(mean, float("nan"), float("nan"), n, confidence, method, False)
        half = stats.norm.ppf(1 - alpha / 2) * x.std(ddof=1) / math.sqrt(n)
        return MonteCarloCI(mean, mean - half, mean + half, n, confidence, method, False)
    if return_range is None:
        raise ValueError(f"method={method!r} needs the known return_range (a, b).")
    lo, hi = map(float, return_range)
    if not hi > lo:
        raise ValueError("return_range must satisfy a < b.")
    span = hi - lo
    if x.min() < lo - 1e-12 * span or x.max() > hi + 1e-12 * span:
        raise ValueError(f"Episode returns [{x.min():g}, {x.max():g}] fall outside return_range [{lo:g}, {hi:g}].")
    if method == "hoeffding":
        half = span * math.sqrt(math.log(2.0 / alpha) / (2.0 * n))
    elif method == "empirical_bernstein":
        if n < 2:
            warnings.warn("The empirical-Bernstein CI needs two episodes.", UndefinedMetricWarning, stacklevel=2)
            return MonteCarloCI(mean, float("nan"), float("nan"), n, confidence, method, True)
        log_term = math.log(4.0 / alpha)
        half = math.sqrt(2.0 * x.var(ddof=1) * log_term / n) + 7.0 * span * log_term / (3.0 * (n - 1))
    else:
        raise ValueError(f"method must be 'hoeffding', 'empirical_bernstein' or 'normal'; got {method!r}.")
    return MonteCarloCI(mean, max(lo, mean - half), min(hi, mean + half), n, confidence, method, True)


@dataclass(frozen=True)
class EpisodeReturnSummary:
    """Per seed, stage and task: the mean episode return (the per-policy estimate ``R``), its Monte Carlo standard
    error (variation over evaluation episodes, not over training runs) and the episode count. Shapes
    ``(n_seeds, K, K)``; entries without episodes are NaN with count 0."""

    mean: np.ndarray
    standard_error: np.ndarray
    counts: np.ndarray


def summarize_episode_returns(episode_returns: Any) -> EpisodeReturnSummary:
    """Reduce raw evaluation returns to per-policy estimates.

    ``episode_returns`` is either an array ``(n_seeds, n_stages, n_tasks, n_episodes)`` with NaN padding where fewer
    episodes were run, or nested sequences ``[seed][stage][task] -> episode returns`` (ragged; ``None`` or empty means
    not evaluated). ``n_stages`` must equal ``n_tasks``.
    """
    if isinstance(episode_returns, np.ndarray):
        if episode_returns.ndim != 4:
            raise ValueError(f"Episode-return arrays must be 4-D (seeds, stages, tasks, episodes); got "
                             f"{episode_returns.shape}.")
        nested = [[[row for row in stage] for stage in seed] for seed in episode_returns.astype(float)]
    else:
        nested = episode_returns
    S = len(nested)
    if S == 0:
        raise ValueError("No seeds.")
    K = len(nested[0])
    mean = np.full((S, K, K), np.nan)
    se = np.full((S, K, K), np.nan)
    counts = np.zeros((S, K, K), dtype=np.int64)
    for s, seed in enumerate(nested):
        if len(seed) != K or any(len(stage) != K for stage in seed):
            raise ValueError(f"Seed {s}: expected {K} stages x {K} tasks.")
        for k, stage in enumerate(seed):
            for i, eps in enumerate(stage):
                if eps is None:
                    continue
                x = np.asarray(eps, dtype=float).ravel()
                x = x[~np.isnan(x)]
                if np.isinf(x).any():
                    raise ValueError(f"Infinite episode return at seed {s}, stage {k}, task {i}.")
                counts[s, k, i] = x.size
                if x.size:
                    mean[s, k, i] = x.mean()
                if x.size > 1:
                    se[s, k, i] = x.std(ddof=1) / math.sqrt(x.size)
    return EpisodeReturnSummary(mean, se, counts)
