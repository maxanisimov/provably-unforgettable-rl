"""Reproducible example: every metric family on the specification's worked example and on a small synthetic study.

    python -m purl.certified_crl.metrics.example

Part 1 recomputes the hand-checkable 3-task example. Part 2 simulates 10 matched seeds of a certified method and a
baseline. It has Monte Carlo evaluation episodes, pre-training evaluations, learning curves, retention thresholds and
certified bounds, and it aggregates them with run-level bootstrap intervals and a paired comparison. The synthetic
numbers illustrate the API only; they are not results.
"""

from __future__ import annotations

import warnings

import numpy as np

from . import (
    CertificationAttempt,
    ContinualMetricWarning,
    ContinualRun,
    EvaluationProtocol,
    LearningCurve,
    ReturnNormalizer,
    aggregate_run_summaries,
    average_forgetting,
    backward_transfer,
    certificate_coverage_audit,
    compare_methods_paired,
    final_average_performance,
    forgetting_by_task,
    markdown_table,
    maximum_threshold_violation,
    monte_carlo_return_ci,
    summarize_continual_learning_run,
    summarize_episode_returns,
    threshold_violation_counts,
    threshold_violations,
)

NAN = np.nan


def worked_example() -> None:
    R = np.array([[90.0, NAN, NAN],
                  [75.0, 85.0, NAN],
                  [60.0, 80.0, 95.0]])
    thresholds = np.array([70.0, 75.0, NAN])
    print("Part 1: worked example, R[k, i] = return on task i after training through task k")
    print(f"  final average performance  {final_average_performance(R):.4f}   (expected 78.3333)")
    print(f"  average forgetting         {average_forgetting(R):.4f}   (expected 17.5)")
    print(f"  backward transfer          {backward_transfer(R):.4f}  (expected -17.5)")
    f = forgetting_by_task(R)
    print(f"  forgetting task 1, task 2  {f[0]:.1f}, {f[1]:.1f}   (expected 30, 5)")
    V = threshold_violations(R, thresholds)
    counts = threshold_violation_counts(R, thresholds)
    print(f"  violations after task 3    task 1 {V[2, 0]:.1f}, task 2 {V[2, 1]:.1f}; max "
          f"{maximum_threshold_violation(R, thresholds)[2]:.1f}; fraction {counts.fraction[2]:.2f}   "
          "(expected 10, 0, 10, 0.5)")


def simulate_run(method: str, seed: int, certified: bool) -> ContinualRun:
    """Three tasks with returns in [0, 1]; 200 Monte Carlo episodes per (stage, task); unequal counts on the last
    stage. The certified method keeps old tasks near their learned value; the baseline forgets."""
    rng = np.random.default_rng(1000 * seed + certified)
    K, episodes = 3, 200
    learned = rng.uniform(0.7, 0.9, K)
    true = np.zeros((K, K))
    for k in range(K):
        for i in range(K):
            if i > k:
                true[k, i] = 0.1 + 0.05 * k  # before training on task i
            elif i == k:
                true[k, i] = learned[i]
            else:
                drop = rng.uniform(0.0, 0.05) if certified else rng.uniform(0.2, 0.5)
                true[k, i] = max(learned[i] - drop * (k - i), 0.0)
    raw = [[[rng.binomial(1, true[k, i], size=episodes if k < K - 1 else episodes // 2 + 50 * i).astype(float)
             for i in range(K)] for k in range(K)]]
    est = summarize_episode_returns(raw)
    curve_x, curve_y, curve_t = [], [], []
    for k in range(K):
        for step in range(1, 6):
            mix = step / 5
            y = true[k - 1].copy() if k > 0 else np.full(K, 0.1)
            y = (1 - mix) * y + mix * true[k]
            curve_x.append(k * 50_000 + step * 10_000)
            curve_y.append(y)
            curve_t.append(k)
    lower = None
    attempts = ()
    if certified:
        guarantee = np.diag(true) - 0.12
        lower = np.full((K, K), NAN)
        for i in range(K):
            lower[i:, i] = guarantee[i]
        attempts = tuple(CertificationAttempt(i, i, "certified" if i < 2 else "certified_after_retry")
                         for i in range(K))
    return ContinualRun(
        returns=est.mean[0], returns_se=est.standard_error[0], method=method, seed=seed,
        evaluation=EvaluationProtocol("monte_carlo", 0.99, 100, "greedy", episodes=episodes,
                                      description="synthetic Bernoulli episode returns"),
        initial_returns=np.full(K, 0.1), lower_bounds=lower, lower_bound_confidence=0.97 if certified else None,
        curve=LearningCurve(curve_x, curve_y, curve_t), certification_attempts=attempts,
        metadata={"true_returns": true})


def synthetic_study() -> None:
    print("\nPart 2: synthetic study, 10 matched seeds per method (illustration only)")
    normalizer = ReturnNormalizer(np.zeros(3), np.ones(3), "0 (minimum return)", "1 (maximum return)")
    thresholds = np.array([0.6, 0.6, 0.6])
    summaries = {}
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", ContinualMetricWarning)
        for method, certified in (("certified", True), ("baseline", False)):
            runs = [simulate_run(method, s, certified) for s in range(10)]
            summaries[method] = [summarize_continual_learning_run(
                r, thresholds=thresholds, threshold_source="0.6 on every task", normalizer=normalizer)
                for r in runs]
            if certified:
                audit = certificate_coverage_audit(runs[0].metadata["true_returns"], runs[0].lower_bounds)
                print(f"  coverage audit against the true returns (seed 0): {audit.n_below} of {audit.n_checked} "
                      "certified entries below their bound")
                mc = certificate_coverage_audit(runs[0].returns, runs[0].lower_bounds, kind="monte_carlo",
                                                episodes=100, return_range=(0.0, 1.0))
                print(f"  same audit from Monte Carlo means ({mc.method}): {mc.n_below} observed below, "
                      f"{mc.n_significant} significant")
        ci = monte_carlo_return_ci(np.r_[np.ones(160), np.zeros(40)], return_range=(0.0, 1.0))
        print(f"  Monte Carlo CI of one policy (Hoeffding, 200 episodes, mean {ci.mean:.2f}): "
              f"[{ci.low:.3f}, {ci.high:.3f}]")
        aggregates = {m: aggregate_run_summaries(s, n_resamples=2000) for m, s in summaries.items()}
        paired = compare_methods_paired(summaries["baseline"], summaries["certified"],
                                        ["final_average_performance", "average_forgetting", "final_max_violation"],
                                        n_resamples=2000)
    metrics = ["final_average_performance", "average_forgetting", "backward_transfer", "forward_transfer",
               "average_isolated_forgetting", "final_max_violation", "checkpoint_violation_rate",
               "certificate_gap_mean", "coverage_n_below", "coverage_n_significant", "certification_success_rate"]
    print()
    print(markdown_table(aggregates, metrics))
    print("\n  Paired (baseline - certified, matched seeds, 95% bootstrap CI over seeds):")
    for row in paired:
        print(f"    {row['metric']:<28} {row['mean_difference']:+.3f}  [{row['ci_low']:+.3f}, {row['ci_high']:+.3f}]")
    print("\n  Bootstrap intervals describe variation over training seeds. The certified bounds hold with probability"
          " 0.97 (here a made-up value) over the data behind each uncertainty set; neither replaces the other.")


if __name__ == "__main__":
    worked_example()
    synthetic_study()
