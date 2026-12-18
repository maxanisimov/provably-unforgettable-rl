"""Per-task return normalisation ``(R - b_i) / (u_i - b_i)``.

``b_i`` is a documented baseline return of task ``i`` (e.g. the minimum achievable return, or the return of the
untrained policy) and ``u_i > b_i`` a documented reference return (e.g. the exact optimum). Normalised returns are not
clipped to [0, 1]: a policy below the baseline stays negative, one above the reference stays above 1.

Thresholds and certified lower bounds are returns too, so they take the same affine map (``ReturnNormalizer.returns``).
Differences of returns (forgetting, transfer, violations, certificate gaps) only scale: ``d / (u_i - b_i)``
(``ReturnNormalizer.differences``). Computing a difference metric on normalised returns therefore equals normalising
the raw difference.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np


@dataclass(frozen=True)
class ReturnNormalizer:
    """Affine per-task map with a recorded provenance for both anchors.

    ``baseline_source`` and ``reference_source`` must say where the anchors come from, e.g. ``"minimum achievable
    return (rewards are non-negative)"`` and ``"exact optimal return (finite-horizon value iteration)"``; reports print
    them next to every normalised number.
    """

    baseline: np.ndarray
    reference: np.ndarray
    baseline_source: str
    reference_source: str

    def __post_init__(self) -> None:
        b = np.array(self.baseline, dtype=float)
        u = np.array(self.reference, dtype=float)
        if b.ndim != 1 or b.shape != u.shape or b.size == 0:
            raise ValueError(f"baseline {b.shape} and reference {u.shape} must be non-empty vectors of equal length.")
        if not (np.isfinite(b).all() and np.isfinite(u).all()):
            raise ValueError("baseline and reference returns must be finite.")
        if np.any(u <= b):
            bad = np.flatnonzero(u <= b).tolist()
            raise ValueError(f"reference must exceed baseline for every task; fails for tasks {bad}.")
        if not self.baseline_source.strip() or not self.reference_source.strip():
            raise ValueError("Document both normalisation anchors (baseline_source and reference_source).")
        object.__setattr__(self, "baseline", b)
        object.__setattr__(self, "reference", u)

    @property
    def n_tasks(self) -> int:
        return int(self.baseline.size)

    @property
    def scale(self) -> np.ndarray:
        """``u_i - b_i`` (> 0): the per-task scale that differences are divided by."""
        return self.reference - self.baseline

    def _broadcast(self, x: np.ndarray, vector: np.ndarray, task_axis: int) -> np.ndarray:
        if x.ndim == 0:
            raise ValueError("Normalise per-task arrays, not scalars.")
        axis = task_axis % x.ndim
        if x.shape[axis] != self.n_tasks:
            raise ValueError(f"Task axis {task_axis} has length {x.shape[axis]}; the normaliser has {self.n_tasks} "
                             "tasks.")
        shape = [1] * x.ndim
        shape[axis] = self.n_tasks
        return vector.reshape(shape)

    def returns(self, values: Any, task_axis: int = -1) -> np.ndarray:
        """Normalise returns, thresholds or certified lower bounds: ``(x - b_i) / (u_i - b_i)``. NaN stays NaN."""
        x = np.asarray(values, dtype=float)
        return (x - self._broadcast(x, self.baseline, task_axis)) / self._broadcast(x, self.scale, task_axis)

    def differences(self, values: Any, task_axis: int = -1) -> np.ndarray:
        """Normalise differences of returns of the same task: ``d / (u_i - b_i)``."""
        x = np.asarray(values, dtype=float)
        return x / self._broadcast(x, self.scale, task_axis)

    def to_dict(self) -> dict:
        return {"baseline": self.baseline.tolist(), "reference": self.reference.tolist(),
                "baseline_source": self.baseline_source, "reference_source": self.reference_source}


def normalize_returns(returns: Any, baseline: Any, reference: Any, *, task_axis: int = -1,
                      baseline_source: str = "user-supplied baseline returns",
                      reference_source: str = "user-supplied reference returns") -> np.ndarray:
    """Functional form of ``ReturnNormalizer(...).returns(returns)``; works for any array with a task axis."""
    return ReturnNormalizer(baseline, reference, baseline_source, reference_source).returns(returns, task_axis)
