"""Data structures, index conventions and the missing-data policy shared by every metric module.

Conventions
-----------
* Tasks and training stages are zero-based. Stage ``k`` is the policy deployed after training through task ``k``, so a
  sequential run over ``K`` tasks has ``K`` stages.
* The performance matrix is ``R[k, i] = J_i(pi^(k))`` (rows: stages, columns: tasks), as in Lopez-Paz & Ranzato (2017).
  The FrozenLake pipeline stores the transpose (``returns_greedy[i][j]`` = task i after task j); ``loaders`` transposes.
* ``R[k, i]`` with ``i > k`` evaluates task ``i`` before it has been trained on. Only forward transfer needs these
  entries. An entry that was not evaluated is NaN, never zero.
* Every per-task array has the task on its last axis: thresholds ``(K,)``, baselines ``(K,)``, lower bounds ``(K, K)``.

Missing data
------------
Every metric computed from ``R`` or from rows of evaluations takes ``missing``:

* ``"propagate"`` (default): a missing required evaluation makes the result NaN, with a ``MissingEvaluationWarning``.
* ``"raise"``: a missing required evaluation raises ``MissingEvaluationError``.
* ``"omit"``: the result uses the available evaluations only, with a ``MissingEvaluationWarning``. This changes the
  metric's definition (fewer tasks enter the average), so report it.

Three functions use a variant:
* The learning-curve functions (``performance``) default to ``"raise"``. They also accept ``"drop"`` as an alias of
  ``"omit"``.
* ``thresholds_relative_to_learned`` accepts ``"raise"`` and ``"omit"`` only, because a NaN threshold means "no
  requirement" and cannot propagate.
* ``forgetting.run_maximum_returns`` takes the maximum over the available evaluations, with a warning.

A metric that is undefined for the input (for example forgetting with a single task, where there is no earlier task)
returns NaN with an ``UndefinedMetricWarning``. No metric silently returns zero.
"""

from __future__ import annotations

import dataclasses
import warnings
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any

import numpy as np

MISSING_POLICIES = ("propagate", "raise", "omit")

CERTIFICATION_OUTCOMES = {
    "certified": "certified region found by the default search",
    "certified_after_retry": "certified region found only by a fallback search (e.g. a smaller initial box)",
    "certified_point_region": "only the point policy itself is certified (degenerate, zero-width region)",
    "not_attempted": "no certification was attempted (e.g. nothing to retain, or the last task of the sequence)",
    "failed_optimization": "the region search found no region that passes the certificate",
    "failed_numerical": "the numerical verification failed (e.g. the float32 deployment check)",
    "infeasible": "the requested guarantee is above what the certificate can establish",
    "failed_unknown": "the attempt failed and the log does not record why",
}
SUCCESS_OUTCOMES = frozenset({"certified", "certified_after_retry", "certified_point_region"})


class ContinualMetricWarning(UserWarning):
    """Base class of the warnings this package emits."""


class UndefinedMetricWarning(ContinualMetricWarning):
    """The metric is undefined for this input; NaN is returned."""


class MissingEvaluationWarning(ContinualMetricWarning):
    """A required evaluation is missing (NaN); the result follows the ``missing`` policy."""


class MissingEvaluationError(ValueError):
    """A required evaluation is missing and ``missing="raise"``, or the protocol never collected it."""


def check_missing_policy(missing: str) -> None:
    if missing not in MISSING_POLICIES:
        raise ValueError(f"missing must be one of {MISSING_POLICIES}; got {missing!r}.")


def undefined(metric: str, reason: str) -> float:
    """Warn that ``metric`` is undefined and return NaN."""
    warnings.warn(f"{metric} is undefined: {reason}. Returning NaN.", UndefinedMetricWarning, stacklevel=3)
    return float("nan")


def report_missing(labels: Sequence[str], missing: str, metric: str) -> None:
    """Raise or warn about the missing evaluations ``labels`` (no-op when there are none)."""
    check_missing_policy(missing)
    if not labels:
        return
    shown = ", ".join(labels[:8]) + (f" and {len(labels) - 8} more" if len(labels) > 8 else "")
    if missing == "raise":
        raise MissingEvaluationError(f"{metric}: missing evaluations {shown}.")
    action = "returning NaN where they are needed" if missing == "propagate" else "using the available entries only"
    warnings.warn(f"{metric}: missing evaluations {shown}; {action}.", MissingEvaluationWarning, stacklevel=3)


def mean_of_terms(terms: np.ndarray, missing: str) -> float:
    """Mean of per-task terms whose NaNs mark missing inputs (already reported by ``report_missing``)."""
    terms = np.asarray(terms, dtype=float)
    if missing == "omit":
        finite = terms[~np.isnan(terms)]
        return float(finite.mean()) if finite.size else float("nan")
    return float(terms.mean())


def max_of_terms(terms: np.ndarray, missing: str) -> float:
    terms = np.asarray(terms, dtype=float)
    if missing == "omit":
        finite = terms[~np.isnan(terms)]
        return float(finite.max()) if finite.size else float("nan")
    return float(terms.max()) if not np.isnan(terms).any() else float("nan")


def min_of_terms(terms: np.ndarray, missing: str) -> float:
    return -max_of_terms(-np.asarray(terms, dtype=float), missing)


def as_performance_matrix(returns: Any, name: str = "returns") -> np.ndarray:
    """Validate a square ``R[stage, task]`` matrix and return it as a float64 copy (``None`` becomes NaN)."""
    R = np.array(returns, dtype=float)
    if R.ndim != 2 or R.shape[0] != R.shape[1]:
        raise ValueError(f"{name} must be a square (K, K) matrix R[stage, task]; got shape {R.shape}.")
    if R.shape[0] == 0:
        raise ValueError(f"{name} is empty.")
    if np.isinf(R).any():
        raise ValueError(f"{name} contains infinite values; mark missing evaluations with NaN.")
    return R


def as_task_vector(values: Any, n_tasks: int, name: str) -> np.ndarray:
    """Validate a per-task vector of length ``n_tasks`` (NaN allowed) and return it as float64."""
    v = np.array(values, dtype=float)
    if v.shape != (n_tasks,):
        raise ValueError(f"{name} must have shape ({n_tasks},), one entry per task; got {v.shape}.")
    if np.isinf(v).any():
        raise ValueError(f"{name} contains infinite values.")
    return v


def as_row_matrix(values: Any, n_tasks: int | None, name: str) -> np.ndarray:
    """Validate an ``(n_rows, K)`` matrix of evaluations (rows: evaluated policies, columns: tasks)."""
    M = np.array(values, dtype=float)
    if M.ndim != 2 or (n_tasks is not None and M.shape[1] != n_tasks):
        expected = "(n, K)" if n_tasks is None else f"(n, {n_tasks})"
        raise ValueError(f"{name} must have shape {expected}; got {M.shape}.")
    if np.isinf(M).any():
        raise ValueError(f"{name} contains infinite values; mark missing evaluations with NaN.")
    return M


@dataclass(frozen=True)
class EvaluationProtocol:
    """How each ``R[k, i]`` was obtained.

    ``return_kind`` is ``"exact"`` (expected return computed on the true model, e.g. by backward induction) or
    ``"monte_carlo"`` (mean return of ``episodes`` sampled episodes). ``gamma`` is the discount of the reported return
    (``None`` for an undiscounted sum). ``execution`` names the evaluated policy, e.g. ``"greedy"`` or
    ``"sampled (temperature 1)"``.
    """

    return_kind: str
    gamma: float | None
    horizon: int | None
    execution: str
    episodes: int | None = None
    description: str = ""

    def __post_init__(self) -> None:
        if self.return_kind not in ("exact", "monte_carlo"):
            raise ValueError(f"return_kind must be 'exact' or 'monte_carlo'; got {self.return_kind!r}.")
        if self.gamma is not None and not 0.0 < float(self.gamma) <= 1.0:
            raise ValueError(f"gamma must be in (0, 1] or None; got {self.gamma}.")
        if self.return_kind == "monte_carlo" and self.episodes is not None and int(self.episodes) < 1:
            raise ValueError("episodes must be positive.")

    @property
    def return_definition(self) -> str:
        horizon = f"{self.horizon}-step " if self.horizon else ""
        discount = "undiscounted" if self.gamma is None or self.gamma == 1.0 else f"discounted (gamma = {self.gamma:g})"
        source = "exact expectation on the true model" if self.return_kind == "exact" else (
            f"Monte Carlo mean over {self.episodes} episodes" if self.episodes else "Monte Carlo mean")
        return f"{horizon}{discount} return of the {self.execution} policy; {source}"

    def to_dict(self) -> dict:
        return dataclasses.asdict(self)


@dataclass(frozen=True)
class InferenceProtocol:
    """Which parameters evaluate task ``i`` at stage ``k``.

    Methods with task-specific parameters (PackNet masks, PNN columns, one network per task) select them with the task
    id at evaluation time; their returns are not those of one shared policy and must not be pooled with shared-policy
    methods silently. ``policy_for_task`` describes the selection, e.g. ``"PackNet mask of task i"``.
    """

    shared_policy: bool
    task_id_required_at_inference: bool
    policy_for_task: str
    task_id_in_observation: bool | None = None

    @property
    def label(self) -> str:
        return "shared policy" if self.shared_policy else "task-specific parameters (selected by the task id)"

    def to_dict(self) -> dict:
        return dataclasses.asdict(self)


SHARED_POLICY = InferenceProtocol(shared_policy=True, task_id_required_at_inference=False,
                                  policy_for_task="the single shared policy of stage k")


@dataclass(frozen=True)
class LearningCurve:
    """Evaluations of every task at intermediate checkpoints (continual evaluation, Powers et al. 2022).

    ``interactions[n]`` is the number of environment interactions since the start of the sequence (cumulative over
    tasks; non-decreasing). ``returns[n, i]`` is the return on task ``i`` at checkpoint ``n`` (NaN if not evaluated).
    ``training_task[n]`` is the task being trained at checkpoint ``n`` (-1 before any training). One checkpoint thus
    evaluates the current task (``i == training_task``), earlier tasks (``i <`` it) and future tasks (``i >`` it).
    """

    interactions: np.ndarray
    returns: np.ndarray
    training_task: np.ndarray

    def __post_init__(self) -> None:
        x = np.asarray(self.interactions, dtype=float)
        Y = as_row_matrix(self.returns, None, "LearningCurve.returns")
        t = np.asarray(self.training_task)
        if x.ndim != 1 or t.ndim != 1 or not (len(x) == len(t) == len(Y)):
            raise ValueError(f"LearningCurve: interactions {x.shape}, training_task {t.shape} and returns {Y.shape} "
                             "must have the same number of checkpoints.")
        if not np.isfinite(x).all():
            raise ValueError("LearningCurve.interactions must be finite.")
        if len(x) > 1 and np.any(np.diff(x) < 0):
            first = int(np.argmax(np.diff(x) < 0))
            raise ValueError(f"LearningCurve.interactions must be non-decreasing (cumulative over the sequence); it "
                             f"decreases after checkpoint {first} ({x[first]:g} -> {x[first + 1]:g}).")
        if not np.issubdtype(t.dtype, np.integer):
            if not np.all(np.equal(np.mod(t, 1), 0)):
                raise ValueError("LearningCurve.training_task must hold integer task indices.")
            t = t.astype(np.int64)
        if len(t) and (t.min() < -1 or t.max() >= Y.shape[1]):
            raise ValueError(f"LearningCurve.training_task must lie in [-1, {Y.shape[1] - 1}].")
        if len(t) > 1 and np.any(np.diff(t) < 0):
            raise ValueError("LearningCurve.training_task must be non-decreasing (tasks are trained in order).")
        object.__setattr__(self, "interactions", x)
        object.__setattr__(self, "returns", Y)
        object.__setattr__(self, "training_task", t.astype(np.int64))

    @property
    def n_tasks(self) -> int:
        return int(self.returns.shape[1])

    def smoothed(self, window: int) -> LearningCurve:
        """Trailing moving average of each task's returns over ``window`` checkpoints (CORA smooths Monte Carlo
        continual-evaluation curves this way before computing its metrics). NaNs are skipped inside a window."""
        if window < 1:
            raise ValueError("window must be >= 1.")
        if window == 1:
            return self
        Y = self.returns
        out = np.full_like(Y, np.nan)
        for n in range(len(Y)):
            block = Y[max(0, n - window + 1): n + 1]
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", RuntimeWarning)
                out[n] = np.nanmean(block, axis=0)
        return LearningCurve(self.interactions, out, self.training_task)


@dataclass(frozen=True)
class CertificationAttempt:
    """One attempt to certify task ``task`` at stage ``stage``; ``outcome`` is a key of ``CERTIFICATION_OUTCOMES``."""

    task: int
    stage: int
    outcome: str
    detail: str = ""

    def __post_init__(self) -> None:
        if self.outcome not in CERTIFICATION_OUTCOMES:
            raise ValueError(f"Unknown certification outcome {self.outcome!r}; expected one of "
                             f"{sorted(CERTIFICATION_OUTCOMES)}.")


@dataclass(frozen=True)
class ResourceUsage:
    """Computation and storage a run used, as logged; ``None`` where its runner does not log the quantity.

    Overheads of storage and computation are among the continual-learning metrics listed by Wang et al. (2024,
    Sec. 2.3), after Chaudhry et al. (2019, A-GEM). Counts are totals over the whole sequence:

    * ``environment_interactions``: every environment step used for learning, including extra rollouts that only feed
      a certificate's confidence set.
    * ``gradient_steps`` and ``replayed_samples``: optimiser updates and samples drawn from a replay memory.
    * ``wall_clock_seconds``: the whole run (training, evaluation, certification). It depends on machine load and
      co-scheduled jobs, so it is not a controlled timing.
    * ``training_seconds``: the training loops only. ``certification_seconds``: the certificate region searches.
    * ``inference_parameters``: the parameters used to act on one task. ``stored_parameters``: every parameter kept
      across tasks (anchors, old copies, columns).
    * ``memory_transitions`` / ``memory_bytes``: replay or episodic memory. ``mask_bits``: PackNet-style masks.
    """

    environment_interactions: int | None = None
    gradient_steps: int | None = None
    replayed_samples: int | None = None
    wall_clock_seconds: float | None = None
    training_seconds: float | None = None
    certification_seconds: float | None = None
    inference_parameters: int | None = None
    stored_parameters: int | None = None
    memory_transitions: int | None = None
    memory_bytes: int | None = None
    mask_bits: int | None = None

    def to_dict(self) -> dict:
        return dataclasses.asdict(self)


@dataclass
class ContinualRun:
    """One independently trained run (one seed) of one method over a task sequence.

    Attributes
    ----------
    returns : (K, K) ``R[k, i]``, the return on task ``i`` of the policy deployed after stage ``k`` (NaN: not
        evaluated). For Monte Carlo evaluations this is the per-policy mean over episodes.
    evaluation, inference : how ``R`` was evaluated and which parameters evaluate each task.
    initial_returns : (K,) returns of the policy before any training (the untrained initialisation), if evaluated.
    returns_se : (K, K) Monte Carlo standard error of each ``R`` entry (variation over evaluation episodes within this
        run; not variation over independently trained runs). ``None`` for exact evaluations.
    lower_bounds : (K, K) certified lower bound on ``R[k, i]``; NaN where nothing is certified. Methods without a
        guarantee leave it ``None``.
    lower_bound_confidence : probability with which all lower bounds of the run hold jointly (``1.0`` for
        certificates on known models; ``1 - K * delta`` for per-task confidence sets with a union bound).
    curve : intermediate evaluations (continual evaluation), if logged.
    certification_attempts : outcomes of every certification attempt, if the method certifies.
    sequential : False for joint (multitask) training, whose stages are not sequential task boundaries.
    resources : computation and storage the run used, as far as its runner logs them.
    """

    returns: np.ndarray
    evaluation: EvaluationProtocol
    inference: InferenceProtocol = SHARED_POLICY
    method: str = ""
    seed: int | None = None
    task_names: tuple[str, ...] | None = None
    initial_returns: np.ndarray | None = None
    returns_se: np.ndarray | None = None
    lower_bounds: np.ndarray | None = None
    lower_bound_confidence: float | None = None
    curve: LearningCurve | None = None
    certification_attempts: tuple[CertificationAttempt, ...] = ()
    sequential: bool = True
    resources: ResourceUsage | None = None
    metadata: dict = field(default_factory=dict)

    def __post_init__(self) -> None:
        self.returns = as_performance_matrix(self.returns)
        K = self.n_tasks
        if self.task_names is None:
            self.task_names = tuple(f"task {i}" for i in range(K))
        elif len(self.task_names) != K:
            raise ValueError(f"task_names has {len(self.task_names)} names for {K} tasks.")
        else:
            self.task_names = tuple(str(n) for n in self.task_names)
        if self.initial_returns is not None:
            self.initial_returns = as_task_vector(self.initial_returns, K, "initial_returns")
        if self.returns_se is not None:
            self.returns_se = as_performance_matrix(self.returns_se, "returns_se")
            if self.returns_se.shape != (K, K):
                raise ValueError("returns_se must have the shape of returns.")
        if self.lower_bounds is not None:
            self.lower_bounds = as_performance_matrix(self.lower_bounds, "lower_bounds")
            if self.lower_bounds.shape != (K, K):
                raise ValueError("lower_bounds must have the shape of returns.")
        if self.lower_bound_confidence is not None and not 0.0 <= float(self.lower_bound_confidence) <= 1.0:
            raise ValueError("lower_bound_confidence must be a probability.")
        if self.curve is not None and self.curve.n_tasks != K:
            raise ValueError(f"curve evaluates {self.curve.n_tasks} tasks; returns has {K}.")
        self.certification_attempts = tuple(self.certification_attempts)

    @property
    def n_tasks(self) -> int:
        return int(self.returns.shape[0])
