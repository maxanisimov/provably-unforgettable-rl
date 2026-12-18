"""Regression tests for defects found in review (each test names the behaviour it pins)."""

from __future__ import annotations

import unittest
import warnings

import numpy as np
from scipy import stats

from .. import (
    METRICS,
    CertificationAttempt,
    ContinualRun,
    EvaluationProtocol,
    LearningCurve,
    MissingEvaluationError,
    MissingEvaluationWarning,
    aggregate_run_summaries,
    bootstrap_metric_ci,
    certification_success_rate,
    compare_methods_paired,
    learning_curve_auc,
    learning_speed_forward_transfer,
    markdown_table,
    run_maximum_returns,
    summarize_continual_learning_run,
    thresholds_relative_to_learned,
)
from ..loaders import run_from_frozenlake_result
from ..report import thresholds_for
from ..tests.helpers import NAN, caught

EXACT = EvaluationProtocol("exact", 0.98, 50, "greedy")
FULL = np.array([[90.0, 20.0, 10.0], [75.0, 85.0, 30.0], [60.0, 80.0, 95.0]])


class LoaderRegressionTest(unittest.TestCase):
    def test_placeholder_zero_guarantee_is_not_a_bound(self):
        result = {"mode": "certified", "policy": "greedy", "gamma": 0.98, "horizon": 50, "seed": 0,
                  "returns_greedy": FULL.T.tolist(), "guaranteed": [55.0, 0.0, 90.0], "joint_confidence": 0.97,
                  "tasks": [{"name": "a", "certificate": {}}, {"name": "b"}, {"name": "c", "certificate": {}}]}
        run = run_from_frozenlake_result(result)
        self.assertTrue(np.isnan(run.lower_bounds[:, 1]).all())
        self.assertEqual(run.lower_bounds[2, 0], 55.0)
        self.assertEqual(run.certification_attempts[1].outcome, "not_attempted")

    def test_old_schema_sampled_run_is_not_loaded_as_greedy(self):
        result = {"mode": "certified", "policy": "sampled", "gamma": 0.98, "horizon": 50, "seed": 0,
                  "returns": FULL.T.tolist(), "guaranteed": [1.0, 1.0, 1.0], "tasks": []}
        with self.assertRaises(KeyError):
            run_from_frozenlake_result(result, policy="greedy")
        self.assertEqual(run_from_frozenlake_result(result, policy="sampled").returns[2, 2], 95.0)

    def test_bounds_of_another_execution_explain_themselves(self):
        result = {"mode": "certified", "policy": "sampled", "gamma": 0.98, "horizon": 50, "seed": 0,
                  "returns_greedy": FULL.T.tolist(), "returns_sampled": FULL.T.tolist(),
                  "guaranteed": [1.0, 1.0, 1.0], "tasks": []}
        s = summarize_continual_learning_run(run_from_frozenlake_result(result, policy="greedy"))
        self.assertIn("covers the sampled policy", s.unavailable["certificate_gap_mean"])


class StatisticsRegressionTest(unittest.TestCase):
    def test_bca_uses_mid_rank_for_ties(self):
        x = np.array([1.0] * 7 + [0.0] * 3)
        ours = bootstrap_metric_ci(x, method="bca", n_resamples=40_000, seed=0)
        ref = stats.bootstrap((x,), np.mean, method="BCa", n_resamples=40_000, random_state=0).confidence_interval
        self.assertAlmostEqual(ours.low, ref.low, delta=0.051)
        self.assertAlmostEqual(ours.high, ref.high, delta=0.051)

    def test_success_rate_cannot_count_not_attempted(self):
        with self.assertRaises(ValueError):
            certification_success_rate([CertificationAttempt(0, 0, "certified")],
                                        success_outcomes={"certified", "not_attempted"})


class SummaryRegressionTest(unittest.TestCase):
    def test_tables_show_n_when_runs_are_dropped(self):
        runs = [ContinualRun(returns=FULL + s, evaluation=EXACT, method="m", seed=s) for s in range(4)]
        runs[0].returns[1, 0] = NAN
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            summaries = [summarize_continual_learning_run(r) for r in runs]
            rows = aggregate_run_summaries(summaries, n_resamples=100)
        table = markdown_table({"m": rows}, ["average_forgetting"])
        self.assertIn("(n=3)", table)

    def test_paired_comparison_needs_seeds(self):
        a = [summarize_continual_learning_run(ContinualRun(returns=FULL, evaluation=EXACT, method="a"))]
        b = [summarize_continual_learning_run(ContinualRun(returns=FULL, evaluation=EXACT, method="b"))]
        with self.assertRaises(ValueError):
            compare_methods_paired(a, b, ["final_average_performance"])

    def test_min_margin_ignores_rows_without_old_tasks(self):
        s = summarize_continual_learning_run(ContinualRun(returns=FULL, evaluation=EXACT, seed=0),
                                             thresholds=[NAN, 50.0, 50.0])
        self.assertEqual(s.scalars["min_retention_margin"], 30.0)

    def test_coverage_with_nothing_checked_is_unavailable(self):
        run = ContinualRun(returns=FULL, evaluation=EXACT, seed=0, lower_bounds=np.full((3, 3), NAN))
        s = summarize_continual_learning_run(run)
        self.assertNotIn("coverage_n_checked", s.scalars)
        self.assertIn("coverage_n_checked", s.unavailable)

    def test_missing_raise_reaches_the_caller(self):
        R = FULL.copy()
        R[0, 1] = NAN
        run = ContinualRun(returns=R, evaluation=EXACT, seed=0, initial_returns=[0.0, 0.0, 0.0])
        with self.assertRaises(MissingEvaluationError):
            summarize_continual_learning_run(run, missing="raise")

    def test_every_metric_is_reported_or_explained(self):
        for run in (ContinualRun(returns=[[1.0]], evaluation=EXACT, seed=0),
                    ContinualRun(returns=FULL, evaluation=EXACT, seed=0, sequential=False),
                    ContinualRun(returns=FULL, evaluation=EXACT, seed=0, lower_bounds=np.full((3, 3), 1.0))):
            s = summarize_continual_learning_run(run)
            for key in METRICS:
                self.assertTrue(key in s.scalars or key in s.unavailable, key)


class MissingPolicyRegressionTest(unittest.TestCase):
    def test_learned_thresholds_with_missing_diagonal(self):
        R = np.array([[1.0, 0.0, 0.0], [0.2, NAN, 0.0], [0.1, 0.0, 1.0]])
        with self.assertRaises(MissingEvaluationError):
            thresholds_relative_to_learned(R, 0.5)
        thr, warned = caught(thresholds_relative_to_learned, R, 0.5, missing="omit")
        self.assertTrue(np.isnan(thr[1]))
        self.assertIn(MissingEvaluationWarning, warned)

    def test_undefined_learning_speed_task_is_not_a_missing_evaluation(self):
        value, _ = caught(learning_speed_forward_transfer, [0.5, 0.9], [0.3, 1.0], missing="raise")
        self.assertTrue(np.isnan(value))

    def test_curve_policy_is_validated_and_propagates(self):
        with self.assertRaises(ValueError):
            learning_curve_auc([0, 1], [0.0, 1.0], missing="ignore")
        value, warned = caught(learning_curve_auc, [0, 1, 2], [0.0, NAN, 1.0], missing="propagate")
        self.assertTrue(np.isnan(value))
        self.assertIn(MissingEvaluationWarning, warned)

    def test_run_maximum_warns_about_missing_curve_values(self):
        curve = LearningCurve([0, 1], [[1.0, NAN], [2.0, 3.0]], [0, 1])
        r_max, warned = caught(run_maximum_returns, curve)
        np.testing.assert_array_equal(r_max, [2.0, 3.0])
        self.assertIn(MissingEvaluationWarning, warned)


class ReportRegressionTest(unittest.TestCase):
    def test_certified_threshold_source_is_constant_per_method(self):
        runs = [ContinualRun(returns=FULL, evaluation=EXACT, seed=s) for s in (0, 1)]
        certified = {0: np.array([50.0, 60.0, NAN])}
        (t0, src0), (t1, src1) = (thresholds_for("certified:cert", r, None, certified) for r in runs)
        self.assertEqual(src0, src1)
        self.assertIsNone(t1)
        np.testing.assert_array_equal(t0, certified[0])


if __name__ == "__main__":
    unittest.main()
