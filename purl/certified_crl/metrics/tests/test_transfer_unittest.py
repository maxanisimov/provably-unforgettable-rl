"""Backward transfer, classical forward transfer, CORA zero-shot transfer and learning-speed transfer."""

from __future__ import annotations

import unittest

import numpy as np

from .. import (
    MissingEvaluationError,
    MissingEvaluationWarning,
    UndefinedMetricWarning,
    average_zero_shot_transfer,
    backward_transfer,
    backward_transfer_by_stage,
    backward_transfer_by_task,
    forward_transfer,
    forward_transfer_by_task,
    learning_speed_forward_transfer,
    learning_speed_forward_transfer_by_task,
    zero_shot_transfer_matrix,
)
from ..tests.helpers import EXAMPLE, NAN, caught

# EXAMPLE with every task also evaluated before its training (upper triangle).
FULL = np.array([[90.0, 20.0, 10.0],
                 [75.0, 85.0, 30.0],
                 [60.0, 80.0, 95.0]])
INITIAL = np.array([5.0, 15.0, 12.0])


class BackwardTransferTest(unittest.TestCase):
    def test_worked_example(self):
        self.assertAlmostEqual(backward_transfer(EXAMPLE), -17.5)
        np.testing.assert_allclose(backward_transfer_by_task(EXAMPLE)[:2], [-30.0, -5.0])
        np.testing.assert_allclose(backward_transfer_by_stage(EXAMPLE)[1:], [-15.0, -17.5])

    def test_positive_backward_transfer(self):
        R = np.array([[50.0, NAN], [70.0, 60.0]])
        self.assertAlmostEqual(backward_transfer(R), 20.0)

    def test_distinct_from_forgetting(self):
        # The intermediate peak (task 0 at stage 1) moves forgetting but not BWT.
        R = np.array([[50.0, NAN, NAN], [90.0, 60.0, NAN], [50.0, 60.0, 70.0]])
        self.assertAlmostEqual(backward_transfer(R), 0.0)

    def test_single_task(self):
        value, warned = caught(backward_transfer, [[1.0]])
        self.assertTrue(np.isnan(value))
        self.assertIn(UndefinedMetricWarning, warned)

    def test_missing_diagonal(self):
        R = EXAMPLE.copy()
        R[1, 1] = NAN
        value, warned = caught(backward_transfer, R)
        self.assertTrue(np.isnan(value))
        self.assertIn(MissingEvaluationWarning, warned)
        value, _ = caught(backward_transfer, R, missing="omit")
        self.assertAlmostEqual(value, -30.0)


class ForwardTransferTest(unittest.TestCase):
    def test_without_pretraining_evaluations_raises(self):
        with self.assertRaisesRegex(MissingEvaluationError, "before it is trained"):
            forward_transfer(EXAMPLE, INITIAL)

    def test_with_pretraining_evaluations(self):
        # (R[0,1] - b_1 + R[1,2] - b_2) / 2 = (20 - 15 + 30 - 12) / 2
        self.assertAlmostEqual(forward_transfer(FULL, INITIAL), 11.5)
        np.testing.assert_allclose(forward_transfer_by_task(FULL, INITIAL)[1:], [5.0, 18.0])
        self.assertTrue(np.isnan(forward_transfer_by_task(FULL, INITIAL)[0]))

    def test_first_baseline_unused(self):
        self.assertAlmostEqual(forward_transfer(FULL, [NAN, 15.0, 12.0]), 11.5)

    def test_partially_missing(self):
        R = FULL.copy()
        R[1, 2] = NAN
        value, warned = caught(forward_transfer, R, INITIAL)
        self.assertTrue(np.isnan(value))
        self.assertIn(MissingEvaluationWarning, warned)
        value, _ = caught(forward_transfer, R, INITIAL, missing="omit")
        self.assertAlmostEqual(value, 5.0)

    def test_single_task_and_bad_baseline(self):
        value, warned = caught(forward_transfer, [[1.0]], [0.0])
        self.assertTrue(np.isnan(value))
        self.assertIn(UndefinedMetricWarning, warned)
        with self.assertRaises(ValueError):
            forward_transfer(FULL, [0.0, 0.0])


class ZeroShotTransferTest(unittest.TestCase):
    def test_hand_computed(self):
        r_max = np.array([90.0, 85.0, 100.0])
        Z = zero_shot_transfer_matrix(FULL, r_max, INITIAL)
        self.assertAlmostEqual(Z[0, 1], (20 - 15) / 85)
        self.assertAlmostEqual(Z[0, 2], (10 - 12) / 100)
        self.assertAlmostEqual(Z[1, 2], (30 - 10) / 100)
        self.assertTrue(np.isnan(Z[np.tril_indices(3)]).all())
        self.assertAlmostEqual(average_zero_shot_transfer(FULL, r_max, INITIAL), np.mean([5 / 85, -0.02, 0.2]))

    def test_needs_pretraining_evaluations(self):
        with self.assertRaises(MissingEvaluationError):
            zero_shot_transfer_matrix(EXAMPLE, [1.0, 1.0, 1.0], INITIAL)


class LearningSpeedTransferTest(unittest.TestCase):
    def test_continual_world_definition(self):
        ft = learning_speed_forward_transfer_by_task([0.8, 0.5, 0.4], [0.6, 0.5, 0.8])
        np.testing.assert_allclose(ft, [0.5, 0.0, -2.0])
        self.assertAlmostEqual(learning_speed_forward_transfer([0.8, 0.5, 0.4], [0.6, 0.5, 0.8]), -0.5)

    def test_reference_at_or_above_one_is_undefined(self):
        ft, warned = caught(learning_speed_forward_transfer_by_task, [0.9, 0.5], [1.0, 0.5])
        self.assertTrue(np.isnan(ft[0]))
        self.assertIn(UndefinedMetricWarning, warned)


if __name__ == "__main__":
    unittest.main()
