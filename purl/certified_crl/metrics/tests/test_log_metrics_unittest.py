"""AIA, stage-wise forward transfer, the anytime-inference AUC and resource overheads (Wang et al. 2024, Sec. 2.3)."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

from .. import (
    ContinualRun,
    EvaluationProtocol,
    LearningCurve,
    MissingEvaluationWarning,
    ResourceUsage,
    UndefinedMetricWarning,
    aggregate_run_summaries,
    anytime_performance_auc,
    anytime_performance_curve,
    average_incremental_performance,
    average_incremental_performance_by_stage,
    forward_transfer,
    forward_transfer_by_stage,
    markdown_table,
    summarize_continual_learning_run,
)
from ..loaders import run_from_discrete_control_seed, run_from_frozenlake_result
from ..tests.helpers import EXAMPLE, NAN, caught

EXACT = EvaluationProtocol("exact", 0.98, 50, "greedy")
FULL = np.array([[90.0, 20.0, 10.0], [75.0, 85.0, 30.0], [60.0, 80.0, 95.0]])
INITIAL = np.array([5.0, 15.0, 12.0])
SINGLE = np.array([88.0, 80.0, 99.0])
CURVE = LearningCurve([10, 20, 30, 40], [[0.2, 0.0, 0.0], [0.4, 0.0, 0.0], [0.4, 0.2, 0.0], [0.3, 0.6, 0.0]],
                      [0, 0, 1, 1])


class AverageIncrementalPerformanceTest(unittest.TestCase):
    def test_worked_example(self):
        # AP_k = 90, 80, 78.33 -> AIA_k = 90, 85, 82.78
        np.testing.assert_allclose(average_incremental_performance_by_stage(EXAMPLE), [90.0, 85.0, 745 / 9])
        self.assertAlmostEqual(average_incremental_performance(EXAMPLE), 745 / 9)

    def test_single_task_and_missing(self):
        self.assertEqual(average_incremental_performance([[3.0]]), 3.0)
        R = EXAMPLE.copy()
        R[1, 1] = NAN
        value, warned = caught(average_incremental_performance, R)
        self.assertTrue(np.isnan(value))
        self.assertIn(MissingEvaluationWarning, warned)


class StagewiseForwardTransferTest(unittest.TestCase):
    def test_before_training(self):
        np.testing.assert_allclose(forward_transfer_by_stage(FULL, INITIAL)[1:], [5.0, 11.5])
        self.assertTrue(np.isnan(forward_transfer_by_stage(FULL, INITIAL)[0]))
        self.assertEqual(forward_transfer(FULL, INITIAL, stage=1), 5.0)
        self.assertEqual(forward_transfer(FULL, INITIAL, stage=2), forward_transfer(FULL, INITIAL))

    def test_single_task(self):
        np.testing.assert_allclose(forward_transfer_by_stage(FULL, SINGLE, variant="single_task")[1:], [5.0, 0.5])
        self.assertEqual(forward_transfer(EXAMPLE, SINGLE, variant="single_task", stage=1), 5.0)

    def test_stage_needs_only_its_own_evaluations(self):
        R = FULL.copy()
        R[1, 2] = NAN  # task 2 never evaluated before training: FWT_1 is still complete
        self.assertEqual(forward_transfer(R, INITIAL, stage=1), 5.0)
        value, warned = caught(forward_transfer, R, INITIAL, stage=2)
        self.assertTrue(np.isnan(value))
        self.assertIn(MissingEvaluationWarning, warned)

    def test_stage_zero_and_range(self):
        value, warned = caught(forward_transfer, FULL, INITIAL, stage=0)
        self.assertTrue(np.isnan(value))
        self.assertIn(UndefinedMetricWarning, warned)
        with self.assertRaises(ValueError):
            forward_transfer(FULL, INITIAL, stage=3)


class AnytimeAUCTest(unittest.TestCase):
    def test_seen_task_curve(self):
        x, y = anytime_performance_curve(CURVE)
        np.testing.assert_allclose(y, [0.2, 0.4, 0.3, 0.45])  # tasks seen: {0}, {0}, {0, 1}, {0, 1}

    def test_right_endpoint_sum(self):
        self.assertAlmostEqual(anytime_performance_auc(CURVE, normalized=False), 10 * (0.2 + 0.4 + 0.3 + 0.45))
        self.assertAlmostEqual(anytime_performance_auc(CURVE), 13.5 / 40)
        self.assertAlmostEqual(anytime_performance_auc(CURVE, start=10.0), 11.5 / 30)

    def test_uneven_spacing_and_untrained_rows(self):
        curve = LearningCurve([0, 10, 40], [[9.0, 9.0], [1.0, 0.0], [0.5, 1.5]], [-1, 0, 1])
        self.assertAlmostEqual(anytime_performance_auc(curve, normalized=False), 10 * 1.0 + 30 * 1.0)

    def test_duplicates_start_and_missing(self):
        curve = LearningCurve([10, 10, 20], [[0.0], [1.0], [1.0]], [0, 0, 0])
        with self.assertRaises(ValueError):
            anytime_performance_auc(curve)
        self.assertAlmostEqual(anytime_performance_auc(curve, duplicates="mean", normalized=False), 5.0 + 10.0)
        with self.assertRaises(ValueError):
            anytime_performance_auc(CURVE, start=15.0)
        holed = LearningCurve([10, 20], [[0.2, NAN], [0.4, 0.6]], [1, 1])
        value, warned = caught(anytime_performance_auc, holed)
        self.assertTrue(np.isnan(value))
        self.assertIn(MissingEvaluationWarning, warned)
        value, _ = caught(anytime_performance_auc, holed, missing="omit")
        self.assertAlmostEqual(value, (10 * 0.2 + 10 * 0.5) / 20)


class SummaryAndCostTest(unittest.TestCase):
    def test_summary_scalars_and_stage_columns(self):
        run = ContinualRun(returns=FULL, evaluation=EXACT, seed=0, initial_returns=INITIAL, curve=CURVE)
        s = summarize_continual_learning_run(run, single_task_returns=SINGLE)
        self.assertAlmostEqual(s.scalars["average_incremental_performance"], np.mean([90, 80, 235 / 3]))
        self.assertAlmostEqual(s.scalars["anytime_performance_auc"], 13.5 / 40)
        self.assertEqual(s.per_stage[1]["fwt_before_training"], 5.0)
        self.assertEqual(s.per_stage[2]["fwt_single_task"], 0.5)
        self.assertAlmostEqual(s.per_stage[2]["average_incremental_performance"], np.mean([90, 80, 235 / 3]))
        self.assertIn("not logged", s.unavailable["gradient_steps"])
        self.assertIn("no certification", s.unavailable["certification_hours"])

    def test_frozenlake_baseline_costs(self):
        tasks = [{"name": f"t{j}", "interactions": 1000, "gradient_steps": 20, "replayed_samples": 5,
                  "ppo_seconds": 30.0,
                  "storage": {"inference_params": 100, "stored_params": 300, "memory_transitions": 50 * (j + 1),
                              "memory_bytes": 10, "mask_bits": 0}} for j in range(3)]
        result = {"mode": "clear", "method": "clear", "seed": 0, "gamma": 0.98, "horizon": 50, "seconds": 7200.0,
                  "returns_greedy": FULL.T.tolist(), "tasks": tasks}
        s = summarize_continual_learning_run(run_from_frozenlake_result(result))
        self.assertEqual(s.scalars["env_interactions"], 3000)
        self.assertEqual(s.scalars["gradient_steps"], 60)
        self.assertEqual(s.scalars["wall_clock_hours"], 2.0)
        self.assertEqual(s.scalars["training_hours"], 90.0 / 3600)
        self.assertEqual(s.scalars["memory_transitions"], 150)  # the final storage, not a sum
        self.assertEqual(s.scalars["stored_parameters"], 300)

    def test_frozenlake_certified_costs(self):
        tasks = [{"name": f"t{j}", "ppo_steps": 1000, "extra_transitions": 500, "ppo_seconds": 10.0,
                  "certificate": {"box_search_seconds": 36.0}} for j in range(3)]
        result = {"mode": "certified", "policy": "greedy", "seed": 0, "gamma": 0.98, "horizon": 50,
                  "seconds": 3600.0, "returns_greedy": FULL.T.tolist(), "guaranteed": [1.0, 1.0, 1.0],
                  "tasks": tasks}
        s = summarize_continual_learning_run(run_from_frozenlake_result(result))
        self.assertEqual(s.scalars["env_interactions"], 4500)  # PPO steps plus confidence-set rollouts
        self.assertAlmostEqual(s.scalars["certification_hours"], 108.0 / 3600)
        self.assertIn("not logged", s.unavailable["stored_parameters"])
        self.assertIn("not logged", s.unavailable["gradient_steps"])

    def test_partial_task_logs_give_no_total(self):
        tasks = [{"name": "a", "interactions": 10, "gradient_steps": 2}, {"name": "b", "interactions": 10},
                 {"name": "c", "interactions": 10, "gradient_steps": 2}]
        result = {"mode": "x", "seed": 0, "gamma": 0.98, "horizon": 50, "returns_greedy": FULL.T.tolist(),
                  "tasks": tasks}
        run = run_from_frozenlake_result(result)
        self.assertEqual(run.resources.environment_interactions, 30)
        self.assertIsNone(run.resources.gradient_steps)

    def test_discrete_costs(self):
        with tempfile.TemporaryDirectory() as tmp:
            seed_dir = Path(tmp) / "seed_0"
            seed_dir.mkdir()
            (Path(tmp) / "config.json").write_text(json.dumps({"sequence": ["l", "r"], "horizon": 200}))
            rows = ["0,init,-1,-1,-1,-1,1.0", "10,end_l,-1,-1,-1,-1,5.0", "20,end_r,-1,-1,-1,-1,7200.0"]
            (seed_dir / "curve.csv").write_text(
                "timesteps,stage,l_return,l_return_greedy,r_return,r_return_greedy,wall_seconds\n" + "\n".join(rows))
            (seed_dir / "certificates.json").write_text(json.dumps(
                [{"after_task": "l", "earlier_tasks": [], "certificate": {"box_search": "default",
                                                                         "box_search_seconds": 18.0},
                  "region_certificates": [{"task": "l", "guaranteed": -2.0}]}]))
            (seed_dir / "done").write_text("1 s\n")
            run = run_from_discrete_control_seed(seed_dir)
        self.assertEqual(run.resources.environment_interactions, 20)
        self.assertEqual(run.resources.wall_clock_seconds, 7200.0)
        self.assertEqual(run.resources.certification_seconds, 18.0)

    def test_large_numbers_are_formatted_as_integers(self):
        runs = [ContinualRun(returns=FULL, evaluation=EXACT, method="m", seed=s,
                             resources=ResourceUsage(environment_interactions=5_000_000 + 1000 * s)) for s in range(2)]
        summaries = [summarize_continual_learning_run(run) for run in runs]
        rows = aggregate_run_summaries(summaries, n_resamples=50)
        self.assertIn("5,000,500 ± 500", markdown_table({"m": rows}, ["env_interactions"]))


if __name__ == "__main__":
    unittest.main()
