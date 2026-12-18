"""Continual-RL evaluation metrics: standard continual-learning metrics, retention against thresholds, certificate
quality, normalisation and statistical uncertainty. Definitions, references and data requirements: ``README.md``.

The main input is the performance matrix ``R[k, i]``, the return on task ``i`` after training through task ``k``
(zero-based; NaN where not evaluated). ``loaders`` builds ``ContinualRun`` objects from the FrozenLake pipeline's
``result.json`` and from the discrete-control runners' ``curve.csv``. ``summary.summarize_continual_learning_run``
computes every applicable metric, and ``python -m purl.certified_crl.metrics.report`` writes the tables, CSV/JSON files and
figures.

This subpackage needs only numpy and scipy (matplotlib for figures). Importing it also imports the parent
``certified_crl`` package, and with it torch.
"""

from __future__ import annotations

from .certification import (
    CertificateGapSummary,
    CertificationSummary,
    CoverageAudit,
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
    isolated_forgetting,
    run_maximum_returns,
)
from .normalization import ReturnNormalizer, normalize_returns
from .performance import (
    anytime_performance_auc,
    anytime_performance_curve,
    average_incremental_performance,
    average_incremental_performance_by_stage,
    average_performance_by_stage,
    final_average_performance,
    learning_curve_auc,
    normalized_learning_curve_auc,
    task_learning_curve,
    task_training_auc,
)
from .plasticity import average_intransigence, intransigence_by_task
from .retention import (
    CheckpointViolationRate,
    ThresholdViolationCounts,
    WorstViolation,
    checkpoint_violation_rate,
    maximum_threshold_violation,
    mean_threshold_violation,
    minimum_retention_margin,
    retention_margins,
    threshold_violation_counts,
    threshold_violations,
    thresholds_relative_to_learned,
    worst_training_violation,
)
from .schemas import (
    CERTIFICATION_OUTCOMES,
    SHARED_POLICY,
    SUCCESS_OUTCOMES,
    CertificationAttempt,
    ContinualMetricWarning,
    ContinualRun,
    EvaluationProtocol,
    InferenceProtocol,
    LearningCurve,
    MissingEvaluationError,
    ResourceUsage,
    MissingEvaluationWarning,
    UndefinedMetricWarning,
)
from .statistics import (
    BootstrapCI,
    EpisodeReturnSummary,
    MonteCarloCI,
    PairedComparison,
    SeedStatistics,
    bootstrap_metric_ci,
    mean_std_se,
    monte_carlo_return_ci,
    paired_bootstrap_difference_ci,
    summarize_episode_returns,
)
from .summary import (
    COST_FIELDS,
    METRICS,
    MetricInfo,
    RunSummary,
    aggregate_run_summaries,
    aggregate_table_rows,
    compare_methods_paired,
    latex_table,
    markdown_table,
    summarize_continual_learning_run,
    write_csv,
    write_json,
)
from .transfer import (
    FWT_VARIANTS,
    average_zero_shot_transfer,
    backward_transfer,
    backward_transfer_by_stage,
    backward_transfer_by_task,
    forward_transfer,
    forward_transfer_by_stage,
    forward_transfer_by_task,
    learning_speed_forward_transfer,
    learning_speed_forward_transfer_by_task,
    zero_shot_transfer_matrix,
)

import types as _types

__all__ = sorted(name for name, value in globals().items()
                 if not name.startswith("_") and name != "annotations" and not isinstance(value, _types.ModuleType))
