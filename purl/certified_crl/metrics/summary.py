"""Per-run summaries, aggregation over seeds, paired comparisons and exports (CSV, JSON, Markdown, LaTeX).

``summarize_continual_learning_run`` computes every metric the run's logged data supports and records, for every
metric it cannot compute, the missing data (``RunSummary.unavailable``) instead of a silent NaN. Warnings raised by
the metric functions are collected in ``RunSummary.notes``.

``aggregate_run_summaries`` aggregates the runs (seeds) of one method under one evaluation and inference protocol. It
refuses to pool different methods or protocols, so task-specific architectures (PackNet, PNN) never merge with
shared-policy methods.
"""

from __future__ import annotations

import csv
import dataclasses
import json
import math
import warnings
from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from .certification import (
    certificate_coverage_audit,
    certificate_gaps,
    certification_success_rate,
    normalized_certificate_gaps,
    summarize_certificate_gaps,
)
from .forgetting import (
    average_forgetting,
    average_forgetting_by_stage,
    average_isolated_forgetting,
    forgetting_by_task,
    forgetting_matrix,
    run_maximum_returns,
)
from .normalization import ReturnNormalizer
from .performance import (
    anytime_performance_auc,
    average_incremental_performance,
    average_incremental_performance_by_stage,
    average_performance_by_stage,
    final_average_performance,
    task_training_auc,
)
from .plasticity import average_intransigence, intransigence_by_task
from .retention import (
    checkpoint_violation_rate,
    maximum_threshold_violation,
    mean_threshold_violation,
    minimum_retention_margin,
    retention_margins,
    threshold_violation_counts,
    threshold_violations,
    worst_training_violation,
)
from .schemas import (
    ContinualMetricWarning,
    ContinualRun,
    LearningCurve,
    MissingEvaluationError,
    as_task_vector,
    mean_of_terms,
    min_of_terms,
    report_missing,
)
from .statistics import (
    EMPIRICAL_INTERVAL,
    bootstrap_metric_ci,
    mean_std_se,
    paired_bootstrap_difference_ci,
)
from .transfer import (
    average_zero_shot_transfer,
    backward_transfer,
    backward_transfer_by_stage,
    backward_transfer_by_task,
    forward_transfer,
    forward_transfer_by_stage,
    forward_transfer_by_task,
    learning_speed_forward_transfer,
)


@dataclass(frozen=True)
class MetricInfo:
    label: str
    better: str  # "higher", "lower" or "" (descriptive)
    source: str  # the reference, or "project-specific"
    requires: str  # the logged data the metric needs


STAGE = "stage-boundary evaluations R[k, i]"
METRICS: dict[str, MetricInfo] = {
    "final_average_performance": MetricInfo("AP", "higher", "Lopez-Paz & Ranzato 2017; Kessler et al. 2023", STAGE),
    "average_incremental_performance": MetricInfo(
        "AIA", "higher", "Hou et al. 2019; Douillard et al. 2020; Wang et al. 2024, eq. 2", STAGE),
    "anytime_performance_auc": MetricInfo(
        "Anytime AUC", "higher", "Koh et al. 2022 (A_AUC; RL adaptation: mean return over seen tasks)",
        "continual-evaluation curve"),
    "average_forgetting": MetricInfo("AF", "lower", "Chaudhry et al. 2018 (peak through the final stage, >= 0)", STAGE),
    "average_forgetting_before_current": MetricInfo(
        "AF (peak before final)", "lower", "Chaudhry et al. 2018, eq. 3 (can be negative)", STAGE),
    "backward_transfer": MetricInfo("BWT", "higher", "Lopez-Paz & Ranzato 2017", STAGE),
    "forward_transfer": MetricInfo("FWT (before training)", "higher", "Lopez-Paz & Ranzato 2017, eq. 4",
                                   "pre-training evaluations R[i-1, i] and the untrained policy's returns"),
    "forward_transfer_single_task": MetricInfo(
        "FWT (vs single-task)", "higher", "Wang et al. 2024 (survey), based on Lopez-Paz & Ranzato 2017",
        "single-task reference policies trained from scratch on each task (same per-task budget)"),
    "average_intransigence": MetricInfo("IM", "lower", "Chaudhry et al. 2018",
                                        "reference policies trained jointly on tasks 1..k for every k"),
    "plasticity": MetricInfo("mean R[i,i]", "higher", "project-specific", STAGE),
    "average_isolated_forgetting": MetricInfo("Isolated F", "lower", "Powers et al. 2022 (CORA, eq. 4)",
                                              "continual-evaluation curve (for r_{i,all,max})"),
    "average_zero_shot_transfer": MetricInfo("Zero-shot Z", "higher", "Powers et al. 2022 (CORA, eq. 5)",
                                             "continual-evaluation curve, pre-training and untrained evaluations"),
    "learning_speed_forward_transfer": MetricInfo(
        "FT (AUC)", "higher", "Wolczyk et al. 2021 (Continual World)",
        "continual-evaluation curve, a return normaliser and single-task reference AUCs"),
    "final_max_violation": MetricInfo("Max viol. (final)", "lower", "project-specific", "retention thresholds"),
    "final_mean_violation": MetricInfo("Mean viol. (final)", "lower", "project-specific", "retention thresholds"),
    "final_violation_fraction": MetricInfo("Frac. viol. (final)", "lower", "project-specific", "retention thresholds"),
    "stage_violation_rate": MetricInfo("Viol. rate (stages)", "lower", "project-specific", "retention thresholds"),
    "worst_stage_violation": MetricInfo("Worst viol. (stages)", "lower", "project-specific", "retention thresholds"),
    "worst_stage_violation_normalized": MetricInfo("Worst viol. (stages, norm.)", "lower", "project-specific",
                                                   "retention thresholds and a return normaliser"),
    "checkpoint_violation_rate": MetricInfo("Viol. rate (checkpoints)", "lower", "project-specific",
                                            "retention thresholds and intermediate checkpoint evaluations"),
    "worst_checkpoint_violation": MetricInfo("Worst viol. (checkpoints)", "lower", "project-specific",
                                             "retention thresholds and intermediate checkpoint evaluations"),
    "worst_checkpoint_violation_normalized": MetricInfo(
        "Worst viol. (checkpoints, norm.)", "lower", "project-specific",
        "retention thresholds, intermediate checkpoint evaluations and a return normaliser"),
    "final_min_retention_margin": MetricInfo("Min margin (final)", "higher", "project-specific",
                                             "retention thresholds"),
    "min_retention_margin": MetricInfo("Min margin (stages)", "higher", "project-specific", "retention thresholds"),
    "certificate_gap_mean": MetricInfo("Cert. gap (mean)", "lower", "project-specific", "certified lower bounds"),
    "certificate_gap_max": MetricInfo("Cert. gap (max)", "lower", "project-specific", "certified lower bounds"),
    "certificate_gap_min": MetricInfo("Cert. gap (min)", "", "project-specific", "certified lower bounds"),
    "certificate_gap_mean_normalized": MetricInfo("Cert. gap (mean, norm.)", "lower", "project-specific",
                                                  "certified lower bounds and a return normaliser"),
    "coverage_n_checked": MetricInfo("Certified entries checked", "", "project-specific", "certified lower bounds"),
    "coverage_n_below": MetricInfo("Returns below bound", "lower", "project-specific",
                                   "certified lower bounds and independently evaluated returns"),
    "coverage_n_significant": MetricInfo("Significantly below bound", "lower", "project-specific",
                                         "certified lower bounds and independently evaluated returns"),
    "certification_success_rate": MetricInfo("Cert. success rate", "higher", "project-specific",
                                             "logged certification attempts"),
    "certification_n_attempted": MetricInfo("Cert. attempts", "", "project-specific", "logged certification attempts"),
    "lower_bound_confidence": MetricInfo("Bound confidence", "", "project-specific", "certified lower bounds"),
}
COST = "Wang et al. 2024, Sec. 2.3 (after Chaudhry et al. 2019)"
# summary key -> (ResourceUsage field, unit factor, label)
COST_FIELDS = {
    "env_interactions": ("environment_interactions", 1.0, "Env. steps"),
    "gradient_steps": ("gradient_steps", 1.0, "Gradient steps"),
    "replayed_samples": ("replayed_samples", 1.0, "Replayed samples"),
    "wall_clock_hours": ("wall_clock_seconds", 1 / 3600, "Wall-clock (h)"),
    "training_hours": ("training_seconds", 1 / 3600, "Training (h)"),
    "certification_hours": ("certification_seconds", 1 / 3600, "Certification (h)"),
    "inference_parameters": ("inference_parameters", 1.0, "Inference params"),
    "stored_parameters": ("stored_parameters", 1.0, "Stored params"),
    "memory_transitions": ("memory_transitions", 1.0, "Memory (transitions)"),
    "memory_bytes": ("memory_bytes", 1.0, "Memory (bytes)"),
    "mask_bits": ("mask_bits", 1.0, "Mask bits"),
}
for _key, (_field, _, _label) in COST_FIELDS.items():
    METRICS[_key] = MetricInfo(_label, "lower", COST, f"resource logs ({_field})")
for _key in ("final_average_performance", "average_incremental_performance", "anytime_performance_auc",
             "average_forgetting", "average_forgetting_before_current",
             "backward_transfer", "forward_transfer", "forward_transfer_single_task", "average_intransigence",
             "plasticity"):
    _info = METRICS[_key]
    METRICS[f"normalized_{_key}"] = MetricInfo(f"{_info.label} (norm.)", _info.better, _info.source,
                                               f"{_info.requires} and a return normaliser")

SEQUENTIAL_ONLY = ("average_incremental_performance", "anytime_performance_auc", "average_forgetting",
                   "average_forgetting_before_current", "backward_transfer", "forward_transfer",
                   "forward_transfer_single_task", "average_intransigence", "plasticity",
                   "average_isolated_forgetting", "average_zero_shot_transfer", "learning_speed_forward_transfer")


@dataclass
class RunSummary:
    """Metrics of one run: scalars, per-task and per-stage tables, unavailable metrics with reasons, notes, and the
    matrices behind them (``returns``, ``forgetting``, ``retention_margins``, ``lower_bounds``, ``certificate_gaps``, all
    ``[stage, task]``; ``curve`` with ``interactions``, ``returns``, ``training_task``)."""

    method: str
    seed: int | None
    scalars: dict = field(default_factory=dict)
    per_task: list = field(default_factory=list)
    per_stage: list = field(default_factory=list)
    unavailable: dict = field(default_factory=dict)
    notes: list = field(default_factory=list)
    protocol: dict = field(default_factory=dict)
    matrices: dict = field(default_factory=dict)

    def to_dict(self) -> dict:
        return dataclasses.asdict(self)


def _diag_terms(R: np.ndarray, missing: str) -> float:
    d = np.diag(R)
    report_missing([f"R[{i},{i}]" for i in np.flatnonzero(np.isnan(d))], missing, "plasticity")
    return mean_of_terms(d, missing)


def summarize_continual_learning_run(run: ContinualRun, *, thresholds: Any = None, threshold_source: str = "",
                                     normalizer: ReturnNormalizer | None = None, reference_task_auc: Any = None,
                                     single_task_returns: Any = None, joint_returns: Any = None,
                                     reference_sources: dict | None = None, violation_tolerance: float = 0.0,
                                     missing: str = "propagate") -> RunSummary:
    """Every applicable metric of one run.

    ``thresholds`` (``J_i^min``, shape ``(K,)``) enables the retention metrics; ``threshold_source`` documents them.
    ``normalizer`` adds normalised variants (and normalised violations and gaps). ``reference_task_auc`` (per-task
    nAUCs of normalised returns of a single-task reference run) enables the learning-speed forward transfer.
    ``single_task_returns[i]`` (``J_i(pi~_i)``: a policy trained from scratch on task ``i`` alone, same per-task
    budget) enables the single-task variant of forward transfer. ``joint_returns[k]`` (``J_k(pi_k^joint)``: a policy
    trained jointly on tasks ``0..k``; NaN where no such run exists) enables intransigence. ``reference_sources``
    records where those references come from.
    ``missing`` is passed to every metric (see ``schemas``). Average forgetting is reported with both peak windows
    (``average_forgetting``: through the final stage, the project definition; ``average_forgetting_before_current``:
    Chaudhry et al.'s original window).
    """
    R = run.returns
    K = run.n_tasks
    s = RunSummary(method=run.method, seed=run.seed)
    s.protocol = {"evaluation": run.evaluation.to_dict(), "return_definition": run.evaluation.return_definition,
                  "inference": run.inference.to_dict(), "inference_label": run.inference.label,
                  "sequential": run.sequential, "task_names": list(run.task_names or ()),
                  "normalizer": None if normalizer is None else normalizer.to_dict(),
                  "thresholds": None if thresholds is None else as_task_vector(thresholds, K, "thresholds").tolist(),
                  "threshold_source": threshold_source, "violation_tolerance": violation_tolerance,
                  "missing_policy": missing,
                  "lower_bound_confidence": run.lower_bound_confidence,
                  "initial_returns_source": run.metadata.get("initial_returns_source"),
                  "reference_sources": dict(reference_sources or {})}
    sc, na = s.scalars, s.unavailable
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always", ContinualMetricWarning)
        _performance_and_transfer(run, R, K, sc, na, normalizer, reference_task_auc, single_task_returns,
                                  joint_returns, missing)
        _retention(run, R, K, sc, na, thresholds, normalizer, violation_tolerance, missing)
        _certification(run, R, K, sc, na, normalizer, missing)
        _resources(run, sc, na)
        s.per_task, s.per_stage = _tables(run, R, K, thresholds, single_task_returns, joint_returns, missing)
        s.matrices = _matrices(run, R, K, thresholds, missing)
    s.notes = sorted({str(w.message) for w in caught if issubclass(w.category, ContinualMetricWarning)})
    _explain_remaining(s, normalizer)
    for key, value in list(sc.items()):
        sc[key] = float(value) if value is not None else float("nan")
    return s


def _explain_remaining(s: RunSummary, normalizer) -> None:
    """Give every metric of ``METRICS`` that is neither reported nor explained a reason."""
    for key in METRICS:
        if key in s.scalars or key in s.unavailable:
            continue
        if key.startswith("normalized_"):
            base = key.removeprefix("normalized_")
            s.unavailable[key] = "needs a return normaliser" if normalizer is None else s.unavailable.get(
                base, "its raw counterpart is unavailable")
        elif key.startswith("certification_"):
            s.unavailable[key] = "no certification attempts were logged"
        else:
            s.unavailable[key] = "not computable from this run's data"


def _reference_gaps(reference: np.ndarray, tasks, what: str) -> str | None:
    absent = [int(i) for i in tasks if np.isnan(reference[i])]
    return f"no {what} for tasks {', '.join(str(i + 1) for i in absent)} (one-based)" if absent else None


def _intransigence(R, K, sc, na, Rn, normalizer, joint_returns, missing) -> None:
    if joint_returns is None:
        na["average_intransigence"] = ("needs, for every k, the return on task k of a policy trained jointly on tasks "
                                       "1..k")
        return
    joint = as_task_vector(joint_returns, K, "joint_returns")
    gaps = _reference_gaps(joint, range(K), "joint-training reference (trained on tasks 1..k)")
    if gaps and missing == "propagate":
        na["average_intransigence"] = gaps + "; train jointly on those prefixes, or pass missing='omit'"
        return
    sc["average_intransigence"] = average_intransigence(R, joint, missing=missing)
    if normalizer is not None:
        sc["normalized_average_intransigence"] = average_intransigence(Rn, normalizer.returns(joint), missing=missing)


def _single_task_transfer(R, K, sc, na, Rn, normalizer, single_task_returns, missing) -> None:
    if single_task_returns is None:
        na["forward_transfer_single_task"] = ("needs the returns of single-task reference policies trained from scratch "
                                              "on each task with the same per-task budget")
        return
    ref = as_task_vector(single_task_returns, K, "single_task_returns")
    gaps = _reference_gaps(ref, range(1, K), "single-task reference")
    if gaps and missing == "propagate":
        na["forward_transfer_single_task"] = gaps
        return
    sc["forward_transfer_single_task"] = forward_transfer(R, ref, variant="single_task", missing=missing)
    if normalizer is not None:
        sc["normalized_forward_transfer_single_task"] = forward_transfer(
            Rn, normalizer.returns(ref), variant="single_task", missing=missing)


def _performance_and_transfer(run, R, K, sc, na, normalizer, reference_task_auc, single_task_returns, joint_returns,
                              missing) -> None:
    sc["final_average_performance"] = final_average_performance(R, missing=missing)
    Rn = None if normalizer is None else normalizer.returns(R)
    if Rn is not None:
        sc["normalized_final_average_performance"] = final_average_performance(Rn, missing=missing)
    if not run.sequential:
        for key in SEQUENTIAL_ONLY:
            na[key] = "joint (multitask) training: its stages are not sequential task boundaries"
        return
    _intransigence(R, K, sc, na, Rn, normalizer, joint_returns, missing)  # defined for a single task too
    sc["average_incremental_performance"] = average_incremental_performance(R, missing=missing)
    if Rn is not None:
        sc["normalized_average_incremental_performance"] = average_incremental_performance(Rn, missing=missing)
    if run.curve is None:
        na["anytime_performance_auc"] = "needs a continual-evaluation curve (evaluations during training)"
    else:
        sc["anytime_performance_auc"] = anytime_performance_auc(run.curve, duplicates="mean", missing=missing)
        if normalizer is not None:
            normed = LearningCurve(run.curve.interactions, normalizer.returns(run.curve.returns),
                                   run.curve.training_task)
            sc["normalized_anytime_performance_auc"] = anytime_performance_auc(normed, duplicates="mean",
                                                                               missing=missing)
    if K < 2:
        for key in SEQUENTIAL_ONLY:
            if key not in sc and key not in na:
                na[key] = "needs at least two tasks"
        return
    _single_task_transfer(R, K, sc, na, Rn, normalizer, single_task_returns, missing)
    for matrix, prefix in ((R, ""), (Rn, "normalized_")):
        if matrix is None:
            continue
        sc[f"{prefix}average_forgetting"] = average_forgetting(matrix, peak="through_current", missing=missing)
        sc[f"{prefix}average_forgetting_before_current"] = average_forgetting(matrix, peak="before_current",
                                                                              missing=missing)
        sc[f"{prefix}backward_transfer"] = backward_transfer(matrix, missing=missing)
        sc[f"{prefix}plasticity"] = _diag_terms(matrix, missing)
    pretraining = not np.isnan(R[np.arange(K - 1), np.arange(1, K)]).all()
    no_pretraining = ("needs each task evaluated before it is trained (R[i-1, i]); this run evaluated seen tasks "
                      "only")
    if run.initial_returns is None:
        na["forward_transfer"] = "needs the untrained policy's returns on every task (initial_returns)"
    elif not pretraining:
        na["forward_transfer"] = no_pretraining
    else:
        sc["forward_transfer"] = forward_transfer(R, run.initial_returns, missing=missing)
        if normalizer is not None:
            sc["normalized_forward_transfer"] = forward_transfer(Rn, normalizer.returns(run.initial_returns),
                                                                 missing=missing)
    if run.curve is None:
        reason = ("needs a continual-evaluation curve: CORA normalises by r_{i,all,max}, the maximum over every "
                  "evaluation timestep, which stage-boundary evaluations only bound from below")
        na["average_isolated_forgetting"] = reason
        na["average_zero_shot_transfer"] = reason
        na["learning_speed_forward_transfer"] = "needs a continual-evaluation curve"
        return
    r_max = run_maximum_returns(run.curve, returns=R, initial_returns=run.initial_returns)
    sc["average_isolated_forgetting"] = average_isolated_forgetting(R, r_max, missing=missing)
    if run.initial_returns is None:
        na["average_zero_shot_transfer"] = "needs the untrained policy's returns (initial_returns)"
    elif not pretraining:
        na["average_zero_shot_transfer"] = no_pretraining
    else:
        sc["average_zero_shot_transfer"] = average_zero_shot_transfer(R, r_max, run.initial_returns, missing=missing)
    if normalizer is None or reference_task_auc is None:
        na["learning_speed_forward_transfer"] = "needs a return normaliser and the single-task reference AUCs"
    else:
        auc = task_training_auc(run.curve, normalizer=normalizer, duplicates="mean", missing=missing)
        sc["learning_speed_forward_transfer"] = learning_speed_forward_transfer(auc, reference_task_auc,
                                                                                missing=missing)


def _retention(run, R, K, sc, na, thresholds, normalizer, tolerance, missing) -> None:
    keys = [k for k, info in METRICS.items() if "retention thresholds" in info.requires]
    if thresholds is None:
        for key in keys:
            na[key] = "needs retention thresholds J_i^min"
        return
    if not run.sequential:
        for key in keys:
            na[key] = "joint (multitask) training: no task is an earlier, previously learned task"
        return
    if K < 2:
        for key in keys:
            na[key] = "needs at least two tasks (no task is old before the second stage)"
        return
    thr = as_task_vector(thresholds, K, "thresholds")
    final = K - 1
    sc["final_max_violation"] = maximum_threshold_violation(R, thr, missing=missing)[final]
    sc["final_mean_violation"] = mean_threshold_violation(R, thr, missing=missing)[final]
    counts = threshold_violation_counts(R, thr, tolerance=tolerance, missing=missing)
    sc["final_violation_fraction"] = counts.fraction[final]
    sc["stage_violation_rate"] = checkpoint_violation_rate(R, thr, tolerance=tolerance, missing=missing).rate
    scales = None if normalizer is None else normalizer.scale
    worst = worst_training_violation(R, thr, scales=scales, missing=missing)
    sc["worst_stage_violation"] = worst.value
    if normalizer is not None:
        sc["worst_stage_violation_normalized"] = worst.normalized_value
    else:
        na["worst_stage_violation_normalized"] = "needs a return normaliser"
    margins = minimum_retention_margin(R, thr, missing=missing)
    sc["final_min_retention_margin"] = margins[final]
    has_old = np.array([np.isfinite(thr[:k]).any() for k in range(K)])  # rows with an old task that has a threshold
    sc["min_retention_margin"] = min_of_terms(margins[has_old], missing) if has_old.any() else float("nan")
    if run.curve is None or not run.sequential:
        reason = "needs evaluations at intermediate checkpoints (a continual-evaluation curve)"
        for key in ("checkpoint_violation_rate", "worst_checkpoint_violation", "worst_checkpoint_violation_normalized"):
            na[key] = reason
        return
    cur = run.curve.training_task
    sc["checkpoint_violation_rate"] = checkpoint_violation_rate(run.curve.returns, thr, current_task=cur,
                                                                tolerance=tolerance, missing=missing).rate
    worst = worst_training_violation(run.curve.returns, thr, current_task=cur, scales=scales, missing=missing)
    sc["worst_checkpoint_violation"] = worst.value
    if normalizer is not None:
        sc["worst_checkpoint_violation_normalized"] = worst.normalized_value
    else:
        na["worst_checkpoint_violation_normalized"] = "needs a return normaliser"


def _certification(run, R, K, sc, na, normalizer, missing) -> None:
    keys = [k for k, info in METRICS.items() if "certified lower bounds" in info.requires]
    if run.lower_bounds is None:
        for key in keys:
            na[key] = run.metadata.get("certificate_note") or "the method certifies no lower bounds"
    else:
        sc["lower_bound_confidence"] = (float("nan") if run.lower_bound_confidence is None
                                        else run.lower_bound_confidence)
        gaps = certificate_gaps(R, run.lower_bounds)
        if np.isnan(gaps).all():
            for key in ("certificate_gap_mean", "certificate_gap_max", "certificate_gap_min",
                        "certificate_gap_mean_normalized"):
                na[key] = "no certified bound on an old task"
        else:
            summary = summarize_certificate_gaps(gaps)
            sc["certificate_gap_mean"], sc["certificate_gap_max"] = summary.mean, summary.max
            sc["certificate_gap_min"] = summary.min
            if normalizer is not None:
                normed = normalized_certificate_gaps(R, run.lower_bounds, normalizer.scale)
                sc["certificate_gap_mean_normalized"] = float(np.nanmean(normed))
            else:
                na["certificate_gap_mean_normalized"] = "needs a return normaliser"
        if run.evaluation.return_kind == "exact":
            audit = certificate_coverage_audit(R, run.lower_bounds, kind="exact")
        elif run.returns_se is not None:
            audit = certificate_coverage_audit(R, run.lower_bounds, kind="monte_carlo",
                                               standard_errors=run.returns_se)
        else:
            audit = None
            for key in ("coverage_n_checked", "coverage_n_below", "coverage_n_significant"):
                na[key] = "Monte Carlo returns without standard errors cannot be audited"
        if audit is not None and audit.n_checked == 0:
            for key in ("coverage_n_checked", "coverage_n_below", "coverage_n_significant"):
                na[key] = "no certified entry has an evaluated return"
        elif audit is not None:
            sc["coverage_n_checked"], sc["coverage_n_below"] = audit.n_checked, audit.n_below
            sc["coverage_n_significant"] = audit.n_significant
    if run.certification_attempts:
        cert = certification_success_rate(run.certification_attempts)
        sc["certification_success_rate"], sc["certification_n_attempted"] = cert.rate, cert.n_attempted
        for outcome, n in cert.counts.items():
            sc[f"certification_outcome_{outcome}"] = n
    elif run.lower_bounds is not None:
        for key in ("certification_success_rate", "certification_n_attempted"):
            na[key] = "no certification attempts were logged"


def _resources(run, sc, na) -> None:
    certifies = run.lower_bounds is not None or bool(run.certification_attempts)
    for key, (field_name, factor, _) in COST_FIELDS.items():
        value = None if run.resources is None else getattr(run.resources, field_name)
        if value is not None:
            sc[key] = float(value) * factor
        elif key == "certification_hours" and not certifies:
            na[key] = "the method runs no certification"
        else:
            na[key] = f"not logged by this run's runner ({field_name})"


def _tables(run, R, K, thresholds, single_task_returns, joint_returns, missing) -> tuple[list, list]:
    names = run.task_names or tuple(f"task {i}" for i in range(K))
    final = K - 1
    sequential = run.sequential and K >= 2
    nan = np.full(K, np.nan)
    forgetting = forgetting_by_task(R, missing=missing) if sequential else nan
    forgetting_before = forgetting_by_task(R, peak="before_current", missing=missing) if sequential else nan
    bwt = backward_transfer_by_task(R, missing=missing) if sequential else np.full(K, np.nan)
    fwt = np.full(K, np.nan)
    if sequential and run.initial_returns is not None:
        try:
            fwt = forward_transfer_by_task(R, run.initial_returns, missing=missing)
        except MissingEvaluationError:
            pass
    single = None if single_task_returns is None else as_task_vector(single_task_returns, K, "single_task_returns")
    joint = None if joint_returns is None else as_task_vector(joint_returns, K, "joint_returns")
    soft = "omit" if missing == "propagate" else missing  # per-task terms: keep the available ones
    fwt_single = (forward_transfer_by_task(R, single, variant="single_task", missing=soft)
                  if sequential and single is not None else np.full(K, np.nan))
    im = intransigence_by_task(R, joint, missing=soft) if run.sequential and joint is not None else np.full(K, np.nan)
    thr = None if thresholds is None or not run.sequential else as_task_vector(thresholds, K, "thresholds")
    V = M = None
    if thr is not None:
        V = threshold_violations(R, thr)
        M = retention_margins(R, thr)
    G = None if run.lower_bounds is None else certificate_gaps(R, run.lower_bounds, previous_only=False)
    per_task = []
    for i in range(K):
        trained = R[i:, i] if sequential else R[:, i]
        row = {"method": run.method, "seed": run.seed, "task": i, "task_name": names[i],
               "final_return": R[final, i], "just_trained_return": R[i, i] if run.sequential else np.nan,
               "peak_return_after_training": float(np.nanmax(trained)) if np.isfinite(trained).any() else np.nan,
               "forgetting": forgetting[i], "forgetting_before_current": forgetting_before[i], "bwt_term": bwt[i],
               "fwt_term": fwt[i], "fwt_single_task_term": fwt_single[i], "intransigence_term": im[i],
               "single_task_reference_return": np.nan if single is None else single[i],
               "joint_reference_return": np.nan if joint is None else joint[i],
               "initial_return": np.nan if run.initial_returns is None else run.initial_returns[i]}
        if thr is not None:
            row.update(threshold=thr[i], final_violation=V[final, i], final_margin=M[final, i])
        if G is not None:
            row.update(final_lower_bound=run.lower_bounds[final, i], final_certificate_gap=G[final, i])
        per_task.append(row)
    ap = average_performance_by_stage(R, missing=missing)
    aia = average_incremental_performance_by_stage(R, missing=missing) if run.sequential else np.full(K, np.nan)
    fwt_stage = fwt_single_stage = np.full(K, np.nan)
    if sequential and run.initial_returns is not None and np.isfinite(R[np.arange(K - 1), np.arange(1, K)]).any():
        fwt_stage = forward_transfer_by_stage(R, run.initial_returns, missing=soft)
    if sequential and single is not None:
        fwt_single_stage = forward_transfer_by_stage(R, single, variant="single_task", missing=soft)
    af = average_forgetting_by_stage(R, missing=missing) if sequential else np.full(K, np.nan)
    bt = backward_transfer_by_stage(R, missing=missing) if sequential else np.full(K, np.nan)
    per_stage = []
    if thr is not None:
        vmax = maximum_threshold_violation(R, thr, missing=missing)
        vmean = mean_threshold_violation(R, thr, missing=missing)
        counts = threshold_violation_counts(R, thr, missing=missing)
        margin = minimum_retention_margin(R, thr, missing=missing)
    for k in range(K):
        row = {"method": run.method, "seed": run.seed, "stage": k, "average_performance": ap[k],
               "average_incremental_performance": aia[k], "average_forgetting": af[k], "backward_transfer": bt[k],
               "fwt_before_training": fwt_stage[k], "fwt_single_task": fwt_single_stage[k]}
        if thr is not None:
            row.update(max_violation=vmax[k], mean_violation=vmean[k], n_violating=int(counts.n_violating[k]),
                       n_eligible=int(counts.n_eligible[k]), min_margin=margin[k])
        if G is not None:
            old = G[k, :k]
            row["mean_certificate_gap_old_tasks"] = float(np.nanmean(old)) if np.isfinite(old).any() else np.nan
        per_stage.append(row)
    return per_task, per_stage


def _matrices(run, R, K, thresholds, missing) -> dict:
    out: dict = {"returns": R.copy()}
    if run.sequential and K >= 2:
        out["forgetting"] = forgetting_matrix(R, missing=missing)
        if thresholds is not None:
            out["retention_margins"] = retention_margins(R, as_task_vector(thresholds, K, "thresholds"))
    if run.lower_bounds is not None:
        out["lower_bounds"] = run.lower_bounds.copy()
        out["certificate_gaps"] = certificate_gaps(R, run.lower_bounds, previous_only=False)
    if run.curve is not None:
        out["curve"] = {"interactions": run.curve.interactions, "returns": run.curve.returns,
                        "training_task": run.curve.training_task}
    return out


def _check_poolable(summaries: Sequence[RunSummary]) -> None:
    if not summaries:
        raise ValueError("No runs to aggregate.")
    first = summaries[0]
    for s in summaries[1:]:
        if s.method != first.method:
            raise ValueError(f"Aggregate one method at a time; got {first.method!r} and {s.method!r}.")
        for key in ("evaluation", "inference", "sequential", "normalizer", "threshold_source"):
            if s.protocol.get(key) != first.protocol.get(key):
                raise ValueError(f"Runs of {first.method!r} differ in their {key} protocol; aggregate them separately.")
    seeds = [s.seed for s in summaries]
    if None not in seeds and len(set(seeds)) != len(seeds):
        raise ValueError(f"Duplicate seeds {seeds}: each run must be an independent training run.")


def aggregate_run_summaries(summaries: Sequence[RunSummary], *, confidence: float = 0.95, n_resamples: int = 10_000,
                            bootstrap_method: str = "percentile", seed: int = 0) -> list[dict]:
    """One row per scalar metric: mean, std, standard error and a bootstrap CI over the independent runs.

    Runs where a metric is undefined (NaN) are dropped for that metric and counted in ``n_undefined``.
    """
    _check_poolable(summaries)
    order = list(METRICS) + sorted({k for s in summaries for k in s.scalars} - set(METRICS))
    rows = []
    for key in order:
        values = np.array([s.scalars.get(key, np.nan) for s in summaries], dtype=float)
        if np.isnan(values).all():
            continue
        finite = values[~np.isnan(values)]
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", ContinualMetricWarning)
            st = mean_std_se(finite)
            ci = bootstrap_metric_ci(finite, n_resamples=n_resamples, confidence=confidence, method=bootstrap_method,
                                     seed=seed)
        info = METRICS.get(key)
        rows.append({"method": summaries[0].method, "metric": key, "label": info.label if info else key,
                     "better": info.better if info else "", "source": info.source if info else "",
                     "mean": st.mean, "std": st.std, "se": st.se, "n": st.n,
                     "n_undefined": int(np.isnan(values).sum()), "ci_low": ci.low, "ci_high": ci.high,
                     "ci_method": ci.method, "confidence": confidence, "interval_kind": EMPIRICAL_INTERVAL,
                     "inference": summaries[0].protocol.get("inference_label", ""),
                     "return_definition": summaries[0].protocol.get("return_definition", "")})
    return rows


def aggregate_table_rows(summaries: Sequence[RunSummary], table: str) -> list[dict]:
    """Mean, standard error and count over seeds of every numeric column of the per-task or per-stage tables."""
    if table not in ("per_task", "per_stage"):
        raise ValueError("table must be 'per_task' or 'per_stage'.")
    _check_poolable(summaries)
    index = "task" if table == "per_task" else "stage"
    grouped: dict = {}
    for s in summaries:
        for row in getattr(s, table):
            grouped.setdefault(row[index], []).append(row)
    out = []
    for idx in sorted(grouped):
        rows = grouped[idx]
        result = {"method": summaries[0].method, index: idx}
        if table == "per_task":
            result["task_name"] = rows[0]["task_name"]
        for key in rows[0]:
            if key in ("method", "seed", "task", "stage", "task_name"):
                continue
            values = np.array([r.get(key, np.nan) for r in rows], dtype=float)
            finite = values[~np.isnan(values)]
            result[f"{key}_mean"] = float(finite.mean()) if finite.size else np.nan
            result[f"{key}_se"] = float(finite.std(ddof=1) / math.sqrt(finite.size)) if finite.size > 1 else np.nan
            result[f"{key}_n"] = int(finite.size)
        out.append(result)
    return out


def compare_methods_paired(summaries_a: Sequence[RunSummary], summaries_b: Sequence[RunSummary],
                           metrics: Iterable[str], *, allow_unmatched: bool = False, **bootstrap_kwargs) -> list[dict]:
    """Method A minus method B per metric on matched seeds (paired bootstrap over seeds).

    ``same_inference_protocol`` flags comparisons between a shared policy and task-specific parameters.
    """
    _check_poolable(summaries_a)
    _check_poolable(summaries_b)
    if any(s.seed is None for s in [*summaries_a, *summaries_b]):
        raise ValueError("Paired comparisons need the seed of every run.")
    fields = ("shared_policy", "task_id_required_at_inference")
    same = all(summaries_a[0].protocol["inference"].get(f) == summaries_b[0].protocol["inference"].get(f)
               for f in fields)
    rows = []
    for key in metrics:
        a = {s.seed: s.scalars.get(key, np.nan) for s in summaries_a}
        b = {s.seed: s.scalars.get(key, np.nan) for s in summaries_b}
        seeds_a = [k for k, v in a.items() if not np.isnan(v)]
        seeds_b = [k for k, v in b.items() if not np.isnan(v)]
        if not (set(seeds_a) & set(seeds_b)):
            continue
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", ContinualMetricWarning)
            result = paired_bootstrap_difference_ci([a[k] for k in seeds_a], [b[k] for k in seeds_b],
                                                    seeds_a=seeds_a, seeds_b=seeds_b,
                                                    allow_unmatched=allow_unmatched, **bootstrap_kwargs)
        rows.append({"method_a": summaries_a[0].method, "method_b": summaries_b[0].method, "metric": key,
                     "mean_difference": result.mean_difference, "ci_low": result.ci.low, "ci_high": result.ci.high,
                     "confidence": result.ci.confidence, "n_pairs": len(result.seeds),
                     "same_inference_protocol": same, "interval_kind": "paired " + EMPIRICAL_INTERVAL})
    return rows


def _jsonable(obj: Any) -> Any:
    if dataclasses.is_dataclass(obj) and not isinstance(obj, type):
        return _jsonable(dataclasses.asdict(obj))
    if isinstance(obj, dict):
        return {str(k): _jsonable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_jsonable(v) for v in obj]
    if isinstance(obj, np.ndarray):
        return _jsonable(obj.tolist())
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (float, np.floating)):
        return None if not math.isfinite(float(obj)) else float(obj)
    if isinstance(obj, (np.bool_,)):
        return bool(obj)
    return obj


def write_json(obj: Any, path: str | Path) -> None:
    """Write ``obj`` (dataclasses and numpy types allowed) as JSON; NaN and infinities become ``null``."""
    Path(path).write_text(json.dumps(_jsonable(obj), indent=1, allow_nan=False), encoding="utf-8")


def write_csv(rows: Sequence[dict], path: str | Path) -> None:
    """Write dict rows to CSV over the union of their keys (first-seen order); NaN stays ``nan``."""
    keys = list(dict.fromkeys(k for r in rows for k in r))
    with Path(path).open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=keys)
        writer.writeheader()
        writer.writerows(rows)


def _cell(row: dict | None, digits: int, interval: str, latex: bool) -> str:
    text = _value_cell(row, digits, interval, latex)
    if row is not None and row.get("n_undefined"):
        text += f" (n={row['n']})"  # runs where the metric is undefined were dropped
    return text


def _value_cell(row: dict | None, digits: int, interval: str, latex: bool) -> str:
    if row is None or row["mean"] is None or not np.isfinite(row["mean"]):
        return "--" if latex else "–"
    count = row.get("metric") in COST_FIELDS and COST_FIELDS[row["metric"]][1] == 1.0
    big = count or abs(row["mean"]) >= 1000  # counts and parameter numbers: integers with thousands separators

    def num(value: float) -> str:
        text = f"{value:,.0f}" if big else f"{value:.{digits}f}"
        return text.replace(",", "{,}") if latex else text

    m = num(row["mean"])
    if interval == "se" and np.isfinite(row["se"]):
        return f"${m} \\pm {num(row['se'])}$" if latex else f"{m} ± {num(row['se'])}"
    if interval == "ci" and np.isfinite(row["ci_low"]):
        lo, hi = num(row["ci_low"]), num(row["ci_high"])
        return f"${m}$ [{lo}, {hi}]" if latex else f"{m} [{lo}, {hi}]"
    return f"${m}$" if latex else m


def _arrow(key: str) -> str:
    better = METRICS[key].better if key in METRICS else ""
    return {"higher": " ↑", "lower": " ↓"}.get(better, "")


def markdown_table(aggregates: dict[str, list[dict]], metrics: Sequence[str], *, labels: dict | None = None,
                   digits: int = 3, interval: str = "se") -> str:
    """Methods x metrics table from ``{method label: aggregate_run_summaries rows}``; ``interval`` is "se" or "ci"."""
    header = ["Method", "Inference", "Seeds"] + [(labels or {}).get(k, METRICS[k].label if k in METRICS else k)
                                                 + _arrow(k) for k in metrics]
    lines = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    for method, rows in aggregates.items():
        by_key = {r["metric"]: r for r in rows}
        n = max((r["n"] + r["n_undefined"] for r in rows), default=0)
        inference = rows[0]["inference"] if rows else ""
        lines.append("| " + " | ".join([method, inference, str(n)] + [_cell(by_key.get(k), digits, interval, False)
                                                                       for k in metrics]) + " |")
    return "\n".join(lines)


def latex_table(aggregates: dict[str, list[dict]], metrics: Sequence[str], *, labels: dict | None = None,
                digits: int = 3, interval: str = "se", caption: str = "", label: str = "tab:continual-metrics") -> str:
    """A booktabs table (methods x metrics) for papers; the caption should state the return definition and that the
    intervals are empirical (over training seeds), not certificates."""
    def esc(text: str) -> str:
        return text.replace("&", r"\&").replace("%", r"\%").replace("_", r"\_").replace("#", r"\#")

    arrows = {"higher": r"$\uparrow$", "lower": r"$\downarrow$"}
    head = [esc((labels or {}).get(k, METRICS[k].label if k in METRICS else k)) + (
        " " + arrows[METRICS[k].better] if k in METRICS and METRICS[k].better in arrows else "") for k in metrics]
    lines = [r"\begin{table}[t]", r"\centering", r"\small", r"\begin{tabular}{l" + "c" * len(metrics) + "}",
             r"\toprule", "Method & " + " & ".join(head) + r" \\", r"\midrule"]
    for method, rows in aggregates.items():
        by_key = {r["metric"]: r for r in rows}
        lines.append(esc(method) + " & " + " & ".join(_cell(by_key.get(k), digits, interval, True) for k in metrics)
                     + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    if caption:
        lines.append(r"\caption{" + esc(caption) + "}")
    lines += [r"\label{" + label + "}", r"\end{table}"]
    return "\n".join(lines)
