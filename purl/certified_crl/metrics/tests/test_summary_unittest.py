"""Run summaries, aggregation over seeds, paired comparisons, exports and the log loaders."""

from __future__ import annotations

import csv
import json
import math
import tempfile
import unittest
from pathlib import Path

import numpy as np

from .. import (
    SHARED_POLICY,
    CertificationAttempt,
    ContinualRun,
    EvaluationProtocol,
    InferenceProtocol,
    LearningCurve,
    ReturnNormalizer,
    aggregate_run_summaries,
    aggregate_table_rows,
    backward_transfer,
    compare_methods_paired,
    final_average_performance,
    latex_table,
    markdown_table,
    summarize_continual_learning_run,
    write_csv,
    write_json,
)
from ..loaders import run_from_discrete_control_seed, run_from_frozenlake_result
from ..tests.helpers import EXAMPLE, EXAMPLE_THRESHOLDS, NAN

EXACT = EvaluationProtocol("exact", 0.98, 50, "greedy")
FULL = np.array([[90.0, 20.0, 10.0], [75.0, 85.0, 30.0], [60.0, 80.0, 95.0]])
BOUNDS = np.array([[55.0, NAN, NAN], [55.0, 70.0, NAN], [55.0, 70.0, 90.0]])


def make_run(seed: int, shift: float = 0.0, method: str = "ours", **kw) -> ContinualRun:
    return ContinualRun(returns=FULL + shift, evaluation=EXACT, method=method, seed=seed,
                        initial_returns=[5.0, 15.0, 12.0], **kw)


class SummaryTest(unittest.TestCase):
    def test_scalars_match_metric_functions(self):
        s = summarize_continual_learning_run(make_run(0), thresholds=EXAMPLE_THRESHOLDS, threshold_source="test")
        self.assertAlmostEqual(s.scalars["final_average_performance"], final_average_performance(FULL))
        self.assertAlmostEqual(s.scalars["average_forgetting"], 17.5)
        self.assertAlmostEqual(s.scalars["backward_transfer"], backward_transfer(FULL))
        self.assertAlmostEqual(s.scalars["forward_transfer"], 11.5)
        self.assertEqual(s.scalars["final_max_violation"], 10.0)
        self.assertEqual(s.scalars["final_violation_fraction"], 0.5)
        self.assertEqual(s.scalars["final_min_retention_margin"], -10.0)
        self.assertEqual(s.per_task[0]["forgetting"], 30.0)
        self.assertEqual(s.per_stage[2]["max_violation"], 10.0)
        self.assertIn("average_isolated_forgetting", s.unavailable)  # no curve
        self.assertIn("certificate_gap_mean", s.unavailable)
        self.assertIn("checkpoint_violation_rate", s.unavailable)

    def test_lower_triangular_run_reports_why_fwt_is_missing(self):
        run = ContinualRun(returns=EXAMPLE, evaluation=EXACT, seed=0, initial_returns=[0.0, 0.0, 0.0])
        s = summarize_continual_learning_run(run)
        self.assertNotIn("forward_transfer", s.scalars)
        self.assertIn("before it is trained", s.unavailable["forward_transfer"])
        s = summarize_continual_learning_run(ContinualRun(returns=FULL, evaluation=EXACT, seed=0))
        self.assertIn("initial_returns", s.unavailable["forward_transfer"])

    def test_curve_and_certificates(self):
        curve = LearningCurve([0, 5, 10, 15, 20, 25, 30], [[30, 5, 5], [90, 20, 10], [70, 40, 20], [75, 85, 30],
                                                            [72, 85, 40], [60, 80, 95], [60, 80, 95]],
                              [0, 0, 1, 1, 2, 2, 2])
        attempts = (CertificationAttempt(0, 0, "certified"), CertificationAttempt(1, 1, "certified_after_retry"),
                    CertificationAttempt(2, 2, "not_attempted"))
        run = make_run(0, curve=curve, lower_bounds=BOUNDS, lower_bound_confidence=0.95,
                       certification_attempts=attempts)
        norm = ReturnNormalizer([0.0, 0.0, 0.0], [100.0, 100.0, 100.0], "zero", "hundred")
        s = summarize_continual_learning_run(run, thresholds=EXAMPLE_THRESHOLDS, normalizer=norm,
                                             reference_task_auc=[0.5, 0.5, 0.5])
        self.assertIn("average_isolated_forgetting", s.scalars)
        self.assertIn("learning_speed_forward_transfer", s.scalars)
        # Checkpoints with an old task: rows 2-6 (row 2: task 0 at exactly 70 complies); violating: rows 5 and 6.
        self.assertAlmostEqual(s.scalars["checkpoint_violation_rate"], 2 / 5)
        self.assertEqual(s.scalars["worst_checkpoint_violation"], 10.0)
        self.assertAlmostEqual(s.scalars["worst_checkpoint_violation_normalized"], 0.1)
        self.assertAlmostEqual(s.scalars["certificate_gap_mean"], 35.0 / 3)
        self.assertEqual(s.scalars["coverage_n_below"], 0)
        self.assertEqual(s.scalars["certification_success_rate"], 1.0)
        self.assertEqual(s.scalars["certification_n_attempted"], 2)
        self.assertEqual(s.scalars["lower_bound_confidence"], 0.95)
        self.assertAlmostEqual(s.scalars["normalized_average_forgetting"], 0.175)
        self.assertIn("curve", s.matrices)

    def test_single_task_and_joint_runs(self):
        s = summarize_continual_learning_run(ContinualRun(returns=[[4.0]], evaluation=EXACT, seed=0),
                                             thresholds=[1.0])
        self.assertEqual(s.scalars["final_average_performance"], 4.0)
        self.assertIn("needs at least two tasks", s.unavailable["average_forgetting"])
        joint = ContinualRun(returns=FULL, evaluation=EXACT, seed=0, sequential=False)
        s = summarize_continual_learning_run(joint, thresholds=EXAMPLE_THRESHOLDS)
        self.assertIn("joint", s.unavailable["backward_transfer"])
        self.assertIn("joint", s.unavailable["final_max_violation"])

    def test_monte_carlo_coverage_needs_standard_errors(self):
        mc = EvaluationProtocol("monte_carlo", 0.98, 50, "greedy", episodes=100)
        run = ContinualRun(returns=FULL, evaluation=mc, seed=0, lower_bounds=BOUNDS)
        s = summarize_continual_learning_run(run)
        self.assertIn("standard errors", s.unavailable["coverage_n_below"])
        run = ContinualRun(returns=FULL, evaluation=mc, seed=0, lower_bounds=BOUNDS, returns_se=np.ones((3, 3)))
        s = summarize_continual_learning_run(run)
        self.assertEqual(s.scalars["coverage_n_below"], 0)


class AggregationTest(unittest.TestCase):
    def test_mean_and_se_over_seeds(self):
        summaries = [summarize_continual_learning_run(make_run(s, shift=d)) for s, d in enumerate((0.0, 2.0, 4.0))]
        rows = {r["metric"]: r for r in aggregate_run_summaries(summaries, n_resamples=500)}
        ap = rows["final_average_performance"]
        self.assertAlmostEqual(ap["mean"], final_average_performance(FULL) + 2.0)
        self.assertAlmostEqual(ap["se"], 2.0 / math.sqrt(3))
        self.assertEqual(ap["n"], 3)
        self.assertIn("not a certificate", ap["interval_kind"])
        per_task = aggregate_table_rows(summaries, "per_task")
        self.assertAlmostEqual(per_task[0]["final_return_mean"], 62.0)

    def test_refuses_to_pool(self):
        a = summarize_continual_learning_run(make_run(0))
        b = summarize_continual_learning_run(make_run(1, method="other"))
        with self.assertRaises(ValueError):
            aggregate_run_summaries([a, b])
        with self.assertRaises(ValueError):
            aggregate_run_summaries([a, summarize_continual_learning_run(make_run(0))])  # duplicate seed
        packnet = InferenceProtocol(False, True, "PackNet mask of task i")
        c = summarize_continual_learning_run(make_run(2, inference=packnet))
        with self.assertRaises(ValueError):
            aggregate_run_summaries([a, c])

    def test_paired_comparison(self):
        ours = [summarize_continual_learning_run(make_run(s, shift=s)) for s in range(4)]
        base = [summarize_continual_learning_run(make_run(s, shift=s - 1.0, method="base")) for s in range(4)]
        rows = compare_methods_paired(ours, base, ["final_average_performance"], n_resamples=200)
        self.assertAlmostEqual(rows[0]["mean_difference"], 1.0)
        self.assertEqual((rows[0]["ci_low"], rows[0]["ci_high"]), (1.0, 1.0))
        self.assertTrue(rows[0]["same_inference_protocol"])

    def test_exports(self):
        summaries = [summarize_continual_learning_run(make_run(s, shift=s)) for s in range(3)]
        rows = aggregate_run_summaries(summaries, n_resamples=200)
        with tempfile.TemporaryDirectory() as tmp:
            write_json([s.to_dict() for s in summaries], Path(tmp) / "s.json")
            loaded = json.loads((Path(tmp) / "s.json").read_text())
            self.assertIsNone(loaded[0]["per_task"][2]["forgetting"])  # NaN -> null
            write_csv(rows, Path(tmp) / "a.csv")
            with (Path(tmp) / "a.csv").open() as handle:
                self.assertEqual(len(list(csv.DictReader(handle))), len(rows))
        table = markdown_table({"ours": rows}, ["final_average_performance", "average_forgetting"])
        self.assertIn("AP ↑", table)
        tex = latex_table({"ours": rows}, ["final_average_performance"], caption="Test")
        self.assertIn(r"\toprule", tex)
        self.assertIn(r"\pm", tex)


class LoaderTest(unittest.TestCase):
    def frozenlake_result(self, **over) -> dict:
        result = {
            "sequence": "toy", "seed": 3, "mode": "certified", "policy": "greedy", "temperature": 1.0, "gamma": 0.98,
            "horizon": 50, "joint_confidence": 0.98,
            # returns_greedy[i][j]: task i after task j (the transpose of R)
            "returns_greedy": FULL.T.tolist(), "returns_sampled": (FULL.T - 1).tolist(),
            "guaranteed": [55.0, 70.0, 0.0],  # task 3 not certified: the runner logs the placeholder 0
            "tasks": [{"task": 1, "name": "a", "ppo_steps": 100, "certificate": {"policy": "greedy"}},
                      {"task": 2, "name": "b", "ppo_steps": 100,
                       "certificate": {"box_search_fallback": "init_half_width 1e-06"}},
                      {"task": 3, "name": "c", "ppo_steps": 100}],
        }
        result.update(over)
        return result

    def test_certified_result(self):
        run = run_from_frozenlake_result(self.frozenlake_result())
        np.testing.assert_array_equal(run.returns, FULL)
        np.testing.assert_array_equal(run.lower_bounds[:, :2], BOUNDS[:, :2])
        self.assertTrue(np.isnan(run.lower_bounds[:, 2]).all())  # the placeholder 0 is no certified bound
        self.assertTrue(np.isnan(run.lower_bounds[0, 1]))
        self.assertEqual(run.lower_bound_confidence, 0.98)
        self.assertEqual([a.outcome for a in run.certification_attempts],
                         ["certified", "certified_after_retry", "not_attempted"])
        self.assertEqual(run.task_names, ("a", "b", "c"))
        self.assertTrue(run.inference.shared_policy)

    def test_certificate_covers_only_its_own_policy(self):
        run = run_from_frozenlake_result(self.frozenlake_result(), policy="sampled")
        self.assertIsNone(run.lower_bounds)
        np.testing.assert_array_equal(run.returns, FULL - 1)
        self.assertIn("covers the greedy policy", run.metadata["certificate_note"])

    def test_baseline_curves_monte_carlo_and_task_specific_inference(self):
        K = 3
        curves = {"task": [1, 1, 2, 2, 3], "step": [50, 100, 50, 90, 50], "greedy": [[1, 0, 0]] * 5,
                  "sampled": [[0, 0, 0]] * 5}
        mc = {"episodes": 10, "estimates": [{"task": i + 1, "after_task": j + 1, "greedy": {"mean": 1.0, "se": 0.1},
                                             "sampled": {"mean": 0.5, "se": 0.1}}
                                            for j in range(K) for i in range(j + 1)]}
        result = self.frozenlake_result(mode="pnn", method="pnn", guaranteed=[None] * K, curves=curves,
                                        monte_carlo=mc, initial_returns_greedy=[0.0, 1.0, 2.0],
                                        inference={"shared_policy": False, "task_id_required_at_inference": True,
                                                   "task_id_in_observation": True},
                                        tasks=[{"task": j + 1, "name": "abc"[j], "interactions": 100}
                                               for j in range(K)])
        run = run_from_frozenlake_result(result, method="crl_pnn")
        self.assertFalse(run.inference.shared_policy)
        self.assertIn("PNN", run.inference.policy_for_task)
        self.assertIsNone(run.lower_bounds)
        # within-task steps -> cumulative; boundary evaluations appended where the curve stops short
        np.testing.assert_array_equal(run.curve.interactions, [50, 100, 150, 190, 200, 250, 300])
        np.testing.assert_array_equal(run.curve.training_task, [0, 0, 1, 1, 1, 2, 2])
        np.testing.assert_array_equal(run.curve.returns[4], FULL[1])
        mc_run = run_from_frozenlake_result(result, returns_source="monte_carlo")
        self.assertEqual(mc_run.evaluation.return_kind, "monte_carlo")
        self.assertTrue(np.isnan(mc_run.returns[0, 1]))
        self.assertEqual(mc_run.returns_se[2, 2], 0.1)

    def test_discrete_control_seed(self):
        with tempfile.TemporaryDirectory() as tmp:
            seed_dir = Path(tmp) / "seed_4"
            seed_dir.mkdir()
            (Path(tmp) / "config.json").write_text(json.dumps({"sequence": ["l", "r"], "horizon": 200}))
            header = "timesteps,stage,l_return,l_return_greedy,r_return,r_return_greedy\n"
            rows = ["0,init,-300,-310,-300,-305", "10,l,-200,-190,-290,-280", "20,end_l,-150,-140,-280,-270",
                    "30,r,-160,-150,-200,-190", "40,end_r,-170,-160,-120,-110"]
            (seed_dir / "curve.csv").write_text(header + "\n".join(rows) + "\n")
            certs = [{"after_task": "l", "earlier_tasks": [], "certificate": {"box_search": "default"},
                      "region_certificates": [{"task": "l", "guaranteed": -180.0, "certified": -150.0}]},
                     {"after_task": "r", "earlier_tasks": [{"task": "l", "guaranteed": -180.0,
                                                            "achieved_greedy_return": -160.0, "holds": True}]}]
            (seed_dir / "certificates.json").write_text(json.dumps(certs))
            with self.assertRaises(FileNotFoundError):
                run_from_discrete_control_seed(seed_dir)
            (seed_dir / "done").write_text("1 s\n")
            run = run_from_discrete_control_seed(seed_dir)
        np.testing.assert_array_equal(run.returns, [[-140.0, -270.0], [-160.0, -110.0]])
        np.testing.assert_array_equal(run.initial_returns, [-310.0, -305.0])
        self.assertEqual(run.lower_bounds[1, 0], -180.0)
        self.assertEqual([a.outcome for a in run.certification_attempts], ["certified", "not_attempted"])
        self.assertIsNone(run.evaluation.gamma)
        self.assertEqual(run.seed, 4)
        np.testing.assert_array_equal(run.curve.training_task, [0, 0, 1, 1])


if __name__ == "__main__":
    unittest.main()
