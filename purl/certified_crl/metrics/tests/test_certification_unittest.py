"""Certificate gaps, success rate and coverage audit."""

from __future__ import annotations

import math
import unittest

import numpy as np

from .. import (
    CertificationAttempt,
    UndefinedMetricWarning,
    certificate_coverage_audit,
    certificate_gaps,
    certification_success_rate,
    normalized_certificate_gaps,
    summarize_certificate_gaps,
)
from ..tests.helpers import EXAMPLE, NAN, caught

# Guarantees 55 (task 0), 70 (task 1), 90 (task 2) from the stage each task was certified.
BOUNDS = np.array([[55.0, NAN, NAN],
                   [55.0, 70.0, NAN],
                   [55.0, 70.0, 90.0]])


class GapTest(unittest.TestCase):
    def test_gaps_on_old_tasks(self):
        G = certificate_gaps(EXAMPLE, BOUNDS)
        self.assertEqual(G[1, 0], 20.0)
        np.testing.assert_allclose(G[2, :2], [5.0, 10.0])
        self.assertTrue(np.isnan(np.diag(G)).all())
        G = certificate_gaps(EXAMPLE, BOUNDS, previous_only=False)
        np.testing.assert_allclose(np.diag(G), [35.0, 15.0, 5.0])

    def test_summary(self):
        s = summarize_certificate_gaps(certificate_gaps(EXAMPLE, BOUNDS))
        self.assertAlmostEqual(s.mean, 35.0 / 3)
        self.assertEqual((s.max, s.min, s.n_entries, s.n_negative), (20.0, 5.0, 3, 0))
        np.testing.assert_allclose(s.per_task_mean[:2], [12.5, 10.0])

    def test_negative_gap_is_reported_not_hidden(self):
        R = EXAMPLE.copy()
        R[2, 0] = 54.0
        s = summarize_certificate_gaps(certificate_gaps(R, BOUNDS))
        self.assertEqual(s.n_negative, 1)
        self.assertEqual(s.min, -1.0)

    def test_normalized(self):
        G = normalized_certificate_gaps(EXAMPLE, BOUNDS, [10.0, 5.0, 1.0])
        np.testing.assert_allclose(G[2, :2], [0.5, 2.0])
        with self.assertRaises(ValueError):
            normalized_certificate_gaps(EXAMPLE, BOUNDS, [10.0, -5.0, 1.0])

    def test_empty(self):
        s, warned = caught(summarize_certificate_gaps, np.full((2, 2), NAN))
        self.assertTrue(np.isnan(s.mean))
        self.assertIn(UndefinedMetricWarning, warned)

    def test_shape_mismatch(self):
        with self.assertRaises(ValueError):
            certificate_gaps(EXAMPLE, np.zeros((2, 2)))


class SuccessRateTest(unittest.TestCase):
    def test_breakdown(self):
        attempts = [CertificationAttempt(0, 0, "certified"), CertificationAttempt(1, 1, "certified_after_retry"),
                    CertificationAttempt(2, 2, "failed_optimization"), CertificationAttempt(3, 3, "not_attempted"),
                    CertificationAttempt(4, 4, "certified_point_region")]
        s = certification_success_rate(attempts)
        self.assertEqual((s.n_attempted, s.n_success), (4, 3))
        self.assertEqual(s.rate, 0.75)
        self.assertEqual(s.counts["failed_optimization"], 1)
        strict = certification_success_rate(attempts, success_outcomes={"certified", "certified_after_retry"})
        self.assertEqual(strict.rate, 0.5)

    def test_empty(self):
        s, warned = caught(certification_success_rate, [])
        self.assertTrue(math.isnan(s.rate))
        self.assertIn(UndefinedMetricWarning, warned)
        s, _ = caught(certification_success_rate, [CertificationAttempt(0, 0, "not_attempted")])
        self.assertTrue(math.isnan(s.rate))

    def test_unknown_outcome(self):
        with self.assertRaises(ValueError):
            CertificationAttempt(0, 0, "maybe")


class CoverageAuditTest(unittest.TestCase):
    def test_exact(self):
        R = EXAMPLE.copy()
        R[2, 1] = 69.0
        audit = certificate_coverage_audit(R, BOUNDS)
        self.assertEqual((audit.n_checked, audit.n_below, audit.n_significant), (6, 1, 1))
        record = audit.below[0]
        self.assertEqual((record.stage, record.task, record.shortfall), (2, 1, 1.0))

    def test_exact_tolerance(self):
        R = BOUNDS - 1e-12
        audit = certificate_coverage_audit(R, BOUNDS)
        self.assertEqual(audit.n_below, 0)

    def test_monte_carlo_hoeffding(self):
        R = EXAMPLE.copy()
        R[2, 1] = 69.0  # 1 below the bound
        audit = certificate_coverage_audit(R, BOUNDS, kind="monte_carlo", episodes=1000, return_range=(0.0, 100.0))
        self.assertEqual(audit.n_below, 1)
        self.assertEqual(audit.n_significant, 0)  # Hoeffding half-width ~ 100 * sqrt(ln 20 / 2000) = 3.9
        self.assertAlmostEqual(audit.below[0].upper_confidence_bound,
                               69.0 + 100.0 * math.sqrt(math.log(20.0) / 2000.0))
        R[2, 1] = 60.0
        audit = certificate_coverage_audit(R, BOUNDS, kind="monte_carlo", episodes=1000, return_range=(0.0, 100.0))
        self.assertEqual(audit.n_significant, 1)

    def test_monte_carlo_normal(self):
        R = EXAMPLE.copy()
        R[2, 1] = 69.0
        se = np.full((3, 3), 0.1)
        audit = certificate_coverage_audit(R, BOUNDS, kind="monte_carlo", standard_errors=se)
        self.assertEqual(audit.n_significant, 1)
        self.assertIn("asymptotic", audit.method)
        with self.assertRaises(ValueError):
            certificate_coverage_audit(R, BOUNDS, kind="monte_carlo")
        with self.assertRaises(ValueError):
            certificate_coverage_audit(R, BOUNDS, kind="bayesian")


if __name__ == "__main__":
    unittest.main()
