"""Learning plasticity: intransigence (Chaudhry et al. 2018; Wang et al. 2024).

Intransigence of task ``k`` (zero-based) compares the return a sequential learner reaches on task ``k`` right after
training on it with the return of a reference policy trained *jointly* on tasks ``0..k``::

    IM_k = J_k(pi_k^joint) - R[k, k]            IM = (1/K) sum_{k=0}^{K-1} IM_k

Chaudhry et al. (2018, Sec. 4) define ``I_k = a*_k - a_{k,k}``, with ``a*_k`` the accuracy on task ``k`` of a model
trained on the union of the data of tasks ``1..k``. Positive ``IM_k``: sequential learning acquires task ``k`` worse
than joint training on the same tasks, i.e. it lacks plasticity. Lower is better; it can be negative.

The references are other training runs. ``joint_returns[k]`` must be ``J_k(pi_k^joint)``: the return on task ``k`` of
a policy trained jointly on tasks ``0..k`` (for ``k = 0``, a policy trained on task 0 alone). Each prefix ``0..k``
needs its own joint run, and the reference's training budget (e.g. ``k + 1`` times the per-task budget) is a protocol
choice to report with the metric.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from .schemas import (
    as_performance_matrix,
    as_task_vector,
    check_missing_policy,
    mean_of_terms,
    report_missing,
)


def intransigence_by_task(returns: Any, joint_returns: Any, *, missing: str = "propagate") -> np.ndarray:
    """``IM_k = J_k(pi_k^joint) - R[k, k]`` for every task. Shape ``(K,)``.

    ``joint_returns[k]`` is the return on task ``k`` of the reference trained jointly on tasks ``0..k``; NaN marks a
    prefix without a joint reference run (a missing evaluation under the ``missing`` policy).
    """
    R = as_performance_matrix(returns)
    check_missing_policy(missing)
    K = len(R)
    joint = as_task_vector(joint_returns, K, "joint_returns")
    diagonal = np.diag(R)
    labels = [f"R[{k},{k}]" for k in np.flatnonzero(np.isnan(diagonal))]
    labels += [f"joint reference for tasks 0..{k}" for k in np.flatnonzero(np.isnan(joint))]
    report_missing(labels, missing, "intransigence")
    return joint - diagonal


def average_intransigence(returns: Any, joint_returns: Any, *, missing: str = "propagate") -> float:
    """``IM = (1/K) sum_k IM_k``, the mean intransigence over all tasks (lower is better)."""
    return mean_of_terms(intransigence_by_task(returns, joint_returns, missing=missing), missing)
