"""Peak-based average forgetting and CORA isolated forgetting."""

from __future__ import annotations

import unittest

import numpy as np

from .. import (
    LearningCurve,
    MissingEvaluationError,
    MissingEvaluationWarning,
    UndefinedMetricWarning,
    average_forgetting,
    average_forgetting_by_stage,
    average_isolated_forgetting,
    forgetting_by_task,
    forgetting_matrix,
    isolated_forgetting,
    run_maximum_returns,
)
from ..tests.helpers import EXAMPLE, NAN, caught


class AverageForgettingTest(unittest.TestCase):
    def test_worked_example(self):
        self.assertAlmostEqual(average_forgetting(EXAMPLE), 17.5)
        np.testing.assert_allclose(forgetting_by_task(EXAMPLE)[:2], [30.0, 5.0])
        self.assertTrue(np.isnan(forgetting_by_task(EXAMPLE)[2]))

    def test_by_stage(self):
        af = average_forgetting_by_stage(EXAMPLE)
        self.assertTrue(np.isnan(af[0]))
        np.testing.assert_allclose(af[1:], [15.0, 17.5])
        F = forgetting_matrix(EXAMPLE)
        np.testing.assert_allclose(F[2, :2], [30.0, 5.0])
        self.assertEqual(F[1, 0], 15.0)
        self.assertTrue(np.isnan(F[0]).all())

    def test_peak_ignores_stages_before_the_task_was_learned(self):
        R = EXAMPLE.copy()
        R[0, 1] = 1000.0  # evaluation of task 1 before it was trained: not a peak
        np.testing.assert_allclose(forgetting_by_task(R)[:2], [30.0, 5.0])

    def test_peak_windows(self):
        # Task 0 improves after stage 1: the project window clips at 0, Chaudhry's original is negative.
        R = np.array([[50.0, NAN, NAN],
                      [40.0, 70.0, NAN],
                      [60.0, 65.0, 80.0]])
        np.testing.assert_allclose(forgetting_by_task(R)[:2], [0.0, 5.0])
        np.testing.assert_allclose(forgetting_by_task(R, peak="before_current")[:2], [-10.0, 5.0])
        self.assertAlmostEqual(average_forgetting(R), 2.5)
        self.assertAlmostEqual(average_forgetting(R, peak="before_current"), -2.5)
        with self.assertRaises(ValueError):
            average_forgetting(R, peak="all")

    def test_through_current_equals_positive_part_of_chaudhry(self):
        rng = np.random.default_rng(3)
        for _ in range(20):
            R = np.tril(rng.normal(size=(5, 5)))
            np.testing.assert_allclose(forgetting_matrix(R), np.where(
                np.isnan(forgetting_matrix(R, peak="before_current")), np.nan,
                np.maximum(forgetting_matrix(R, peak="before_current"), 0.0)))

    def test_single_task_is_undefined(self):
        value, warned = caught(average_forgetting, [[10.0]])
        self.assertTrue(np.isnan(value))
        self.assertIn(UndefinedMetricWarning, warned)
        value, warned = caught(average_forgetting, EXAMPLE, stage=0)
        self.assertTrue(np.isnan(value))

    def test_negative_returns(self):
        R = np.array([[-110.0, NAN], [-180.0, -105.0]])
        self.assertAlmostEqual(average_forgetting(R), 70.0)

    def test_missing_evaluations(self):
        R = EXAMPLE.copy()
        R[1, 0] = NAN  # inside task 0's peak window
        value, warned = caught(average_forgetting, R)
        self.assertTrue(np.isnan(value))
        self.assertIn(MissingEvaluationWarning, warned)
        value, _ = caught(average_forgetting, R, missing="omit")
        self.assertAlmostEqual(value, 17.5)  # peak 90 is still observed
        with self.assertRaises(MissingEvaluationError):
            average_forgetting(R, missing="raise")
        R = EXAMPLE.copy()
        R[2, 0] = NAN  # the current evaluation itself: task 0 drops out under omit
        value, _ = caught(average_forgetting, R, missing="omit")
        self.assertAlmostEqual(value, 5.0)

    def test_multiple_seeds_average_of_per_seed_forgetting(self):
        stack = np.stack([EXAMPLE, EXAMPLE + np.array([[0, 0, 0], [0, -10, 0], [0, 0, 0]])])
        per_seed = [average_forgetting(R) for R in stack]
        self.assertEqual(per_seed, [17.5, 15.0])  # seed 1: task 1 peaks at 80 (stage 2), so it forgets nothing


class IsolatedForgettingTest(unittest.TestCase):
    def test_hand_computed(self):
        r_max = np.array([100.0, 90.0, 95.0])
        F = isolated_forgetting(EXAMPLE, r_max)
        self.assertAlmostEqual(F[1, 0], (90 - 75) / 100)
        self.assertAlmostEqual(F[2, 0], (75 - 60) / 100)
        self.assertAlmostEqual(F[2, 1], (85 - 80) / 90)
        self.assertTrue(np.isnan(F[np.triu_indices(3)]).all())
        self.assertAlmostEqual(average_isolated_forgetting(EXAMPLE, r_max), np.mean([0.15, 0.15, 5 / 90]))
        self.assertAlmostEqual(average_isolated_forgetting(EXAMPLE, r_max, scale=10.0),
                               10 * np.mean([0.15, 0.15, 5 / 90]))

    def test_isolated_differs_from_peak_forgetting(self):
        # Isolated forgetting attributes each drop to the task that caused it, not to the cumulative peak.
        F = isolated_forgetting(EXAMPLE, [90.0, 85.0, 95.0])
        self.assertNotAlmostEqual(np.nanmean(F), average_forgetting(EXAMPLE))

    def test_normaliser_uses_absolute_maximum(self):
        R = np.array([[-100.0, NAN], [-150.0, -120.0]])
        F = isolated_forgetting(R, [-90.0, -110.0])
        self.assertAlmostEqual(F[1, 0], 50.0 / 90.0)

    def test_zero_normaliser(self):
        F, warned = caught(isolated_forgetting, EXAMPLE, [0.0, 90.0, 95.0])
        self.assertTrue(np.isnan(F[1, 0]))
        self.assertIn(UndefinedMetricWarning, warned)

    def test_run_maximum_returns_uses_every_evaluation(self):
        curve = LearningCurve([0, 10, 20], [[95.0, 1.0, 0.0], [92.0, 88.0, 0.0], [91.0, 86.0, 99.0]], [0, 1, 2])
        np.testing.assert_allclose(run_maximum_returns(curve), [95.0, 88.0, 99.0])
        np.testing.assert_allclose(run_maximum_returns(curve, returns=EXAMPLE, initial_returns=[0.0, 0.0, 120.0]),
                                   [95.0, 88.0, 120.0])
        with self.assertRaises(ValueError):
            run_maximum_returns(curve, returns=np.zeros((2, 2)))

    def test_single_task(self):
        value, warned = caught(average_isolated_forgetting, [[1.0]], [1.0])
        self.assertTrue(np.isnan(value))
        self.assertIn(UndefinedMetricWarning, warned)


if __name__ == "__main__":
    unittest.main()
