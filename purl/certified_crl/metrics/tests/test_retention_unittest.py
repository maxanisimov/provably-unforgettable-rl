"""Retention metrics against thresholds J_i^min."""

from __future__ import annotations

import unittest

import numpy as np

from .. import (
    MissingEvaluationError,
    MissingEvaluationWarning,
    UndefinedMetricWarning,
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
from ..tests.helpers import EXAMPLE, EXAMPLE_THRESHOLDS, NAN, caught


class StageViolationTest(unittest.TestCase):
    def test_worked_example(self):
        V = threshold_violations(EXAMPLE, EXAMPLE_THRESHOLDS)
        np.testing.assert_allclose(V[2, :2], [10.0, 0.0])
        self.assertTrue(np.isnan(V[2, 2]))  # current task: not an old task
        vmax = maximum_threshold_violation(EXAMPLE, EXAMPLE_THRESHOLDS)
        self.assertEqual(vmax[2], 10.0)
        self.assertEqual(vmax[1], 0.0)  # stage 1: task 0 at 75 >= 70
        counts = threshold_violation_counts(EXAMPLE, EXAMPLE_THRESHOLDS)
        self.assertEqual(counts.fraction[2], 0.5)
        self.assertEqual(int(counts.n_violating[2]), 1)
        self.assertEqual(mean_threshold_violation(EXAMPLE, EXAMPLE_THRESHOLDS)[2], 5.0)

    def test_stage_zero_has_no_old_task(self):
        self.assertTrue(np.isnan(maximum_threshold_violation(EXAMPLE, EXAMPLE_THRESHOLDS)[0]))
        self.assertTrue(np.isnan(threshold_violation_counts(EXAMPLE, EXAMPLE_THRESHOLDS).fraction[0]))

    def test_margins(self):
        M = retention_margins(EXAMPLE, EXAMPLE_THRESHOLDS)
        np.testing.assert_allclose(M[2, :2], [-10.0, 5.0])
        np.testing.assert_allclose(minimum_retention_margin(EXAMPLE, EXAMPLE_THRESHOLDS)[1:], [5.0, -10.0])

    def test_include_current_and_missing_thresholds(self):
        thr = np.array([70.0, 90.0, 100.0])
        V = threshold_violations(EXAMPLE, thr, include_current=True)
        np.testing.assert_allclose(np.diag(V), [0.0, 5.0, 5.0])
        V = threshold_violations(EXAMPLE, [NAN, 90.0, 100.0])
        self.assertTrue(np.isnan(V[:, 0]).all())  # no requirement on task 0

    def test_tolerance_only_affects_counting(self):
        R = np.array([[1.0, NAN], [1.0 - 1e-12, 1.0]])
        thr = [1.0, NAN]
        self.assertEqual(threshold_violation_counts(R, thr).fraction[1], 1.0)
        self.assertEqual(threshold_violation_counts(R, thr, tolerance=1e-9).fraction[1], 0.0)
        self.assertGreater(maximum_threshold_violation(R, thr)[1], 0.0)

    def test_missing(self):
        R = EXAMPLE.copy()
        R[2, 1] = NAN
        vmax, warned = caught(maximum_threshold_violation, R, EXAMPLE_THRESHOLDS)
        self.assertTrue(np.isnan(vmax[2]))
        self.assertIn(MissingEvaluationWarning, warned)
        vmax, _ = caught(maximum_threshold_violation, R, EXAMPLE_THRESHOLDS, missing="omit")
        self.assertEqual(vmax[2], 10.0)
        counts, _ = caught(threshold_violation_counts, R, EXAMPLE_THRESHOLDS)
        self.assertTrue(np.isnan(counts.fraction[2]))
        counts, _ = caught(threshold_violation_counts, R, EXAMPLE_THRESHOLDS, missing="omit")
        self.assertEqual(counts.fraction[2], 1.0)
        with self.assertRaises(MissingEvaluationError):
            maximum_threshold_violation(R, EXAMPLE_THRESHOLDS, missing="raise")

    def test_shapes(self):
        with self.assertRaises(ValueError):
            threshold_violations(EXAMPLE, [1.0, 2.0])
        with self.assertRaises(ValueError):
            threshold_violations(np.zeros((4, 3)), [1.0, 2.0, 3.0])  # rows need current_task
        with self.assertRaises(ValueError):
            threshold_violations(np.zeros((2, 3)), [1.0, 2.0, 3.0], current_task=[0, 5])


class CheckpointViolationRateTest(unittest.TestCase):
    # Six evaluated checkpoints: two while training task 0 (no old task yet), two on task 1, two on task 2.
    RETURNS = np.array([[50.0, 0.0, 0.0],
                        [90.0, 0.0, 0.0],
                        [80.0, 40.0, 0.0],
                        [60.0, 85.0, 0.0],
                        [72.0, 85.0, 50.0],
                        [72.0, 70.0, 95.0]])
    TASK = np.array([0, 0, 1, 1, 2, 2])

    def test_counts_only_eligible_evaluated_checkpoints(self):
        rate = checkpoint_violation_rate(self.RETURNS, EXAMPLE_THRESHOLDS, current_task=self.TASK)
        # Eligible: rows 2-5. Violating: row 3 (task 0 at 60 < 70) and row 5 (task 1 at 70 < 75).
        self.assertEqual((rate.n_violating, rate.n_eligible), (2, 4))
        self.assertEqual(rate.rate, 0.5)
        self.assertEqual(rate.unit, "evaluated checkpoints")
        self.assertIn("not observed", rate.note)

    def test_stage_boundary_rows(self):
        rate = checkpoint_violation_rate(EXAMPLE, EXAMPLE_THRESHOLDS)
        self.assertEqual((rate.n_violating, rate.n_eligible), (1, 2))

    def test_no_eligible_checkpoint(self):
        rate, warned = caught(checkpoint_violation_rate, self.RETURNS[:2], EXAMPLE_THRESHOLDS,
                              current_task=self.TASK[:2])
        self.assertTrue(np.isnan(rate.rate))
        self.assertIn(UndefinedMetricWarning, warned)

    def test_ambiguous_checkpoints(self):
        R = self.RETURNS.copy()
        R[4, 1] = NAN  # row 4: task 0 compliant, task 1 not evaluated
        rate, _ = caught(checkpoint_violation_rate, R, EXAMPLE_THRESHOLDS, current_task=self.TASK)
        self.assertTrue(np.isnan(rate.rate))
        self.assertEqual(rate.n_ambiguous, 1)
        rate, _ = caught(checkpoint_violation_rate, R, EXAMPLE_THRESHOLDS, current_task=self.TASK, missing="omit")
        self.assertEqual(rate.rate, 0.5)


class WorstViolationTest(unittest.TestCase):
    def test_raw_and_normalised_maxima_can_differ(self):
        R = np.array([[100.0, NAN, NAN],
                      [70.0, 1.0, NAN],
                      [95.0, 0.2, 5.0]])
        thr = np.array([90.0, 0.9, NAN])
        worst = worst_training_violation(R, thr, scales=[100.0, 1.0, 1.0])
        self.assertEqual((worst.value, worst.row, worst.task), (20.0, 1, 0))
        self.assertAlmostEqual(worst.normalized_value, 0.7)
        self.assertEqual((worst.normalized_row, worst.normalized_task), (2, 1))

    def test_over_checkpoints(self):
        worst = worst_training_violation(CheckpointViolationRateTest.RETURNS, EXAMPLE_THRESHOLDS,
                                         current_task=CheckpointViolationRateTest.TASK)
        self.assertEqual((worst.value, worst.row, worst.task), (10.0, 3, 0))

    def test_invalid_scales(self):
        with self.assertRaises(ValueError):
            worst_training_violation(EXAMPLE, EXAMPLE_THRESHOLDS, scales=[1.0, 0.0, 1.0])

    def test_single_task(self):
        worst, warned = caught(worst_training_violation, [[1.0]], [2.0])
        self.assertTrue(np.isnan(worst.value))
        self.assertIn(UndefinedMetricWarning, warned)


class RelativeThresholdTest(unittest.TestCase):
    def test_floor_and_fraction(self):
        np.testing.assert_allclose(thresholds_relative_to_learned(EXAMPLE, 0.9), [81.0, 76.5, 85.5])
        np.testing.assert_allclose(thresholds_relative_to_learned(-EXAMPLE, 0.5, floor=-200.0),
                                   [-145.0, -142.5, -147.5])


if __name__ == "__main__":
    unittest.main()
