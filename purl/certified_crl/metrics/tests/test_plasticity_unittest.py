"""Intransigence, the single-task variant of forward transfer, and their summary and report wiring."""

from __future__ import annotations

import argparse
import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

from .. import (
    ContinualRun,
    EvaluationProtocol,
    MissingEvaluationError,
    MissingEvaluationWarning,
    ReturnNormalizer,
    UndefinedMetricWarning,
    average_intransigence,
    forward_transfer,
    forward_transfer_by_task,
    intransigence_by_task,
    summarize_continual_learning_run,
)
from ..report import build_references
from ..tests.helpers import EXAMPLE, NAN, caught

EXACT = EvaluationProtocol("exact", None, 200, "greedy")
FULL = np.array([[90.0, 20.0, 10.0], [75.0, 85.0, 30.0], [60.0, 80.0, 95.0]])
INITIAL = np.array([5.0, 15.0, 12.0])
SINGLE = np.array([88.0, 80.0, 99.0])  # J_i of a policy trained from scratch on task i alone
JOINT = np.array([92.0, 88.0, 100.0])  # J_k of a policy trained jointly on tasks 0..k


class ForwardTransferVariantTest(unittest.TestCase):
    def test_single_task_variant(self):
        # (1/(K-1)) sum_{i>=1} (R[i,i] - J_i(pi~_i)) = ((85 - 80) + (95 - 99)) / 2
        self.assertAlmostEqual(forward_transfer(FULL, SINGLE, variant="single_task"), 0.5)
        np.testing.assert_allclose(forward_transfer_by_task(FULL, SINGLE, variant="single_task")[1:], [5.0, -4.0])
        self.assertTrue(np.isnan(forward_transfer_by_task(FULL, SINGLE, variant="single_task")[0]))

    def test_single_task_variant_needs_no_pretraining_evaluations(self):
        self.assertAlmostEqual(forward_transfer(EXAMPLE, SINGLE, variant="single_task"), 0.5)
        with self.assertRaises(MissingEvaluationError):
            forward_transfer(EXAMPLE, INITIAL)  # the before-training variant does

    def test_default_variant_is_unchanged(self):
        self.assertAlmostEqual(forward_transfer(FULL, INITIAL), 11.5)
        self.assertAlmostEqual(forward_transfer(FULL, INITIAL, variant="before_training"), 11.5)
        with self.assertRaises(ValueError):
            forward_transfer(FULL, INITIAL, variant="zero_shot")

    def test_reference_of_first_task_unused_and_missing_references(self):
        self.assertAlmostEqual(forward_transfer(FULL, [NAN, 80.0, 99.0], variant="single_task"), 0.5)
        value, warned = caught(forward_transfer, FULL, [88.0, NAN, 99.0], variant="single_task")
        self.assertTrue(np.isnan(value))
        self.assertIn(MissingEvaluationWarning, warned)
        value, _ = caught(forward_transfer, FULL, [88.0, NAN, 99.0], variant="single_task", missing="omit")
        self.assertAlmostEqual(value, -4.0)

    def test_single_task_sequence(self):
        value, warned = caught(forward_transfer, [[1.0]], [1.0], variant="single_task")
        self.assertTrue(np.isnan(value))
        self.assertIn(UndefinedMetricWarning, warned)


class IntransigenceTest(unittest.TestCase):
    def test_hand_computed(self):
        np.testing.assert_allclose(intransigence_by_task(EXAMPLE, JOINT), [2.0, 3.0, 5.0])
        self.assertAlmostEqual(average_intransigence(EXAMPLE, JOINT), 10.0 / 3.0)

    def test_negative_when_sequential_beats_joint(self):
        self.assertAlmostEqual(average_intransigence(EXAMPLE, [80.0, 85.0, 95.0]), -10.0 / 3.0)

    def test_single_task(self):
        self.assertEqual(average_intransigence([[4.0]], [5.0]), 1.0)

    def test_missing_joint_prefix(self):
        joint = np.array([92.0, NAN, 100.0])
        value, warned = caught(average_intransigence, EXAMPLE, joint)
        self.assertTrue(np.isnan(value))
        self.assertIn(MissingEvaluationWarning, warned)
        value, _ = caught(average_intransigence, EXAMPLE, joint, missing="omit")
        self.assertAlmostEqual(value, 3.5)
        with self.assertRaises(MissingEvaluationError):
            average_intransigence(EXAMPLE, joint, missing="raise")

    def test_shapes(self):
        with self.assertRaises(ValueError):
            average_intransigence(EXAMPLE, [1.0, 2.0])


class SummaryWiringTest(unittest.TestCase):
    def run_(self, **kw):
        return ContinualRun(returns=FULL, evaluation=EXACT, method="m", seed=0, initial_returns=INITIAL, **kw)

    def test_both_variants_and_intransigence(self):
        norm = ReturnNormalizer([0.0, 0.0, 0.0], [100.0, 100.0, 100.0], "zero", "hundred")
        s = summarize_continual_learning_run(self.run_(), single_task_returns=SINGLE, joint_returns=JOINT,
                                             normalizer=norm, reference_sources={"single_task": "test"})
        self.assertAlmostEqual(s.scalars["forward_transfer"], 11.5)
        self.assertAlmostEqual(s.scalars["forward_transfer_single_task"], 0.5)
        self.assertAlmostEqual(s.scalars["average_intransigence"], 10.0 / 3.0)
        self.assertAlmostEqual(s.scalars["normalized_forward_transfer_single_task"], 0.005)
        self.assertAlmostEqual(s.scalars["normalized_average_intransigence"], 0.1 / 3.0)
        self.assertEqual(s.per_task[1]["fwt_single_task_term"], 5.0)
        self.assertEqual(s.per_task[2]["intransigence_term"], 5.0)
        self.assertEqual(s.protocol["reference_sources"], {"single_task": "test"})

    def test_reasons_when_references_are_missing(self):
        s = summarize_continual_learning_run(self.run_())
        self.assertIn("single-task", s.unavailable["forward_transfer_single_task"])
        self.assertIn("jointly", s.unavailable["average_intransigence"])
        s = summarize_continual_learning_run(self.run_(), joint_returns=[92.0, NAN, NAN])
        self.assertIn("2, 3", s.unavailable["average_intransigence"])
        self.assertEqual(s.per_task[0]["intransigence_term"], 2.0)  # available prefixes still in the table
        s = summarize_continual_learning_run(self.run_(), joint_returns=[92.0, NAN, NAN], missing="omit")
        self.assertAlmostEqual(s.scalars["average_intransigence"], 2.0)

    def test_joint_runs_get_neither(self):
        run = ContinualRun(returns=FULL, evaluation=EXACT, seed=0, sequential=False)
        s = summarize_continual_learning_run(run, single_task_returns=SINGLE, joint_returns=JOINT)
        self.assertIn("joint", s.unavailable["average_intransigence"])
        self.assertIn("joint", s.unavailable["forward_transfer_single_task"])


def write_discrete_run(root: Path, name: str, rows: list[str], names=("a", "b", "c")) -> Path:
    run = root / name
    (run / "seed_0").mkdir(parents=True)
    (run / "config.json").write_text(json.dumps({"sequence": list(names), "horizon": 200}))
    header = "timesteps,stage," + ",".join(f"{n}_return,{n}_return_greedy" for n in names) + "\n"
    (run / "seed_0" / "curve.csv").write_text(header + "\n".join(rows) + "\n")
    (run / "seed_0" / "done").write_text("1 s\n")
    return run


class ReportReferenceTest(unittest.TestCase):
    def test_single_task_and_joint_references_pair_by_seed(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            single = write_discrete_run(tmp, "single", ["0,init,0,0,0,0,0,0", "1,end_a,0,7,0,0,0,0",
                                                        "2,end_b,0,7,0,8,0,0", "3,end_c,0,7,0,8,0,9"])
            joint3 = write_discrete_run(tmp, "joint3", ["0,init,0,0,0,0,0,0", "3,end_c,0,1,0,2,0,6"])
            args = argparse.Namespace(source="discrete", policy="greedy", missing="propagate",
                                      single_task_run=str(single), joint_reference=[f"1={single}", f"3={joint3}"])
            refs = build_references(args, None, None, 3)
            np.testing.assert_array_equal(refs["single_task"][(0, None)], [7.0, 8.0, 9.0])
            np.testing.assert_array_equal(refs["joint"][(0, None)], [7.0, NAN, 6.0])
            self.assertIn("joint_tasks_1..3", refs["sources"])
            args.joint_reference = [f"4={joint3}"]
            with self.assertRaises(SystemExit):
                build_references(args, None, None, 3)


if __name__ == "__main__":
    unittest.main()
