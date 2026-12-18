"""Average performance, learning-curve AUC and return normalisation."""

from __future__ import annotations

import unittest

import numpy as np

from .. import (
    LearningCurve,
    MissingEvaluationError,
    MissingEvaluationWarning,
    ReturnNormalizer,
    UndefinedMetricWarning,
    average_forgetting,
    average_performance_by_stage,
    backward_transfer,
    final_average_performance,
    learning_curve_auc,
    normalize_returns,
    normalized_learning_curve_auc,
    task_learning_curve,
    task_training_auc,
)
from ..tests.helpers import EXAMPLE, NAN, caught


class AveragePerformanceTest(unittest.TestCase):
    def test_worked_example(self):
        self.assertAlmostEqual(final_average_performance(EXAMPLE), 78.3333333333, places=8)
        np.testing.assert_allclose(average_performance_by_stage(EXAMPLE), [90.0, 80.0, 235 / 3])

    def test_single_task(self):
        self.assertEqual(final_average_performance([[3.5]]), 3.5)
        np.testing.assert_array_equal(average_performance_by_stage([[3.5]]), [3.5])

    def test_negative_returns(self):
        R = np.array([[-100.0, NAN], [-150.0, -120.0]])
        self.assertAlmostEqual(final_average_performance(R), -135.0)

    def test_future_task_entries_do_not_enter_ap_k(self):
        R = EXAMPLE.copy()
        R[0, 1:] = 1e6  # pre-training evaluations of future tasks
        np.testing.assert_allclose(average_performance_by_stage(R), average_performance_by_stage(EXAMPLE))
        self.assertAlmostEqual(final_average_performance(R), final_average_performance(EXAMPLE))

    def test_missing_policies(self):
        R = EXAMPLE.copy()
        R[2, 1] = NAN
        value, warned = caught(final_average_performance, R)
        self.assertTrue(np.isnan(value))
        self.assertIn(MissingEvaluationWarning, warned)
        with self.assertRaises(MissingEvaluationError):
            final_average_performance(R, missing="raise")
        value, warned = caught(final_average_performance, R, missing="omit")
        self.assertAlmostEqual(value, 77.5)
        self.assertIn(MissingEvaluationWarning, warned)
        with self.assertRaises(ValueError):
            final_average_performance(R, missing="ignore")

    def test_shape_and_value_validation(self):
        with self.assertRaises(ValueError):
            final_average_performance(np.zeros((2, 3)))
        with self.assertRaises(ValueError):
            final_average_performance(np.zeros(3))
        with self.assertRaises(ValueError):
            final_average_performance(np.zeros((0, 0)))
        with self.assertRaises(ValueError):
            final_average_performance([[1.0, np.inf], [0.0, 1.0]])

    def test_none_is_missing(self):
        value, _ = caught(final_average_performance, [[1.0, None], [None, 2.0]])
        self.assertTrue(np.isnan(value))


class LearningCurveAUCTest(unittest.TestCase):
    def test_trapezoid(self):
        x, y = [0, 10, 30], [0.0, 1.0, 1.0]
        self.assertAlmostEqual(learning_curve_auc(x, y), 0.5 * 10 + 1.0 * 20)
        self.assertAlmostEqual(normalized_learning_curve_auc(x, y), 25.0 / 30.0)

    def test_constant_curve_naucs_to_its_value(self):
        self.assertAlmostEqual(normalized_learning_curve_auc([5, 6, 100], [-3.0, -3.0, -3.0]), -3.0)

    def test_non_monotonic_interactions_raise(self):
        with self.assertRaisesRegex(ValueError, "sorted"):
            learning_curve_auc([0, 20, 10], [0.0, 1.0, 2.0])

    def test_repeated_interactions(self):
        with self.assertRaisesRegex(ValueError, "Repeated"):
            learning_curve_auc([0, 10, 10, 20], [0.0, 1.0, 3.0, 2.0])
        # duplicates averaged: points (0, 0), (10, 2), (20, 2)
        self.assertAlmostEqual(learning_curve_auc([0, 10, 10, 20], [0.0, 1.0, 3.0, 2.0], duplicates="mean"), 30.0)

    def test_missing_measurements(self):
        with self.assertRaises(MissingEvaluationError):
            learning_curve_auc([0, 10, 20], [0.0, NAN, 2.0])
        value, warned = caught(learning_curve_auc, [0, 10, 20], [0.0, NAN, 2.0], missing="drop")
        self.assertAlmostEqual(value, 20.0)
        self.assertIn(MissingEvaluationWarning, warned)

    def test_too_few_points(self):
        value, warned = caught(learning_curve_auc, [5], [1.0])
        self.assertTrue(np.isnan(value))
        self.assertIn(UndefinedMetricWarning, warned)
        value, warned = caught(normalized_learning_curve_auc, [5, 5], [1.0, 2.0], duplicates="mean")
        self.assertTrue(np.isnan(value))
        self.assertIn(UndefinedMetricWarning, warned)

    def test_shape_mismatch(self):
        with self.assertRaises(ValueError):
            learning_curve_auc([0, 1, 2], [0.0, 1.0])

    def test_curve_windows(self):
        curve = LearningCurve(interactions=[0, 10, 20, 30, 40],
                              returns=[[0, 0], [1, 0], [1, 0.5], [0.5, 1], [0.2, 1]],
                              training_task=[0, 0, 0, 1, 1])
        x, y = task_learning_curve(curve, 1, window="training")
        np.testing.assert_array_equal(x, [30, 40])
        np.testing.assert_array_equal(y, [1, 1])
        x, y = task_learning_curve(curve, 0, window="sequence")
        self.assertEqual(len(x), 5)
        np.testing.assert_allclose(task_training_auc(curve), [normalized_learning_curve_auc([0, 10, 20], [0, 1, 1]),
                                                              1.0])

    def test_curve_validation(self):
        with self.assertRaisesRegex(ValueError, "non-decreasing"):
            LearningCurve([0, 20, 10], [[0.0], [1.0], [2.0]], [0, 0, 0])
        with self.assertRaises(ValueError):
            LearningCurve([0, 10], [[0.0], [1.0]], [1, 0])
        with self.assertRaises(ValueError):
            LearningCurve([0, 10], [[0.0], [1.0]], [0, 3])

    def test_smoothing(self):
        curve = LearningCurve([0, 1, 2], [[0.0], [3.0], [6.0]], [0, 0, 0])
        np.testing.assert_allclose(curve.smoothed(2).returns[:, 0], [0.0, 1.5, 4.5])


class NormalizationTest(unittest.TestCase):
    def test_reference_must_exceed_baseline(self):
        with self.assertRaises(ValueError):
            ReturnNormalizer([0.0, 1.0], [1.0, 1.0], "b", "u")
        with self.assertRaises(ValueError):
            ReturnNormalizer([0.0], [1.0], "", "u")

    def test_no_clipping(self):
        out = normalize_returns([[-1.0, 3.0]], [0.0, 0.0], [2.0, 2.0])
        np.testing.assert_allclose(out, [[-0.5, 1.5]])

    def test_task_axis_for_raw_episode_arrays(self):
        norm = ReturnNormalizer([0.0, 10.0], [1.0, 20.0], "b", "u")
        raw = np.ones((3, 2, 2, 4)) * np.array([1.0, 20.0])[None, None, :, None]
        np.testing.assert_allclose(norm.returns(raw, task_axis=-2), 1.0)
        with self.assertRaises(ValueError):
            norm.returns(np.ones((2, 3)))

    def test_different_reward_scales_become_comparable(self):
        # Task 0 in [0, 1], task 1 in [-200, 0]: the same relative drop must give the same normalised forgetting.
        R = np.array([[1.0, NAN], [0.5, 0.0]])
        R2 = np.array([[0.0, NAN], [-100.0, 0.0]])
        a = ReturnNormalizer([0.0, 0.0], [1.0, 1.0], "b", "u")
        b = ReturnNormalizer([-200.0, -200.0], [0.0, 0.0], "b", "u")
        self.assertAlmostEqual(average_forgetting(a.returns(R)), average_forgetting(b.returns(R2)))
        self.assertAlmostEqual(backward_transfer(b.returns(R2)), b.differences([backward_transfer(R2), 0.0])[0])

    def test_differences_equal_difference_of_normalised(self):
        norm = ReturnNormalizer([1.0, -5.0, 0.0], [2.0, 5.0, 100.0], "b", "u")
        R = EXAMPLE
        thr = np.array([70.0, 75.0, 0.0])
        lhs = norm.returns(R) - norm.returns(thr)
        rhs = norm.differences(R - thr)
        np.testing.assert_allclose(lhs, rhs)


if __name__ == "__main__":
    unittest.main()
