"""Across-seed statistics, run-level bootstrap, paired comparisons and Monte Carlo return intervals."""

from __future__ import annotations

import math
import unittest

import numpy as np
from scipy import stats

from .. import (
    UndefinedMetricWarning,
    average_forgetting,
    bootstrap_metric_ci,
    mean_std_se,
    monte_carlo_return_ci,
    paired_bootstrap_difference_ci,
    summarize_episode_returns,
)
from ..tests.helpers import EXAMPLE, NAN, caught


class SeedStatisticsTest(unittest.TestCase):
    def test_mean_std_se(self):
        s = mean_std_se([1.0, 2.0, 3.0, 4.0])
        self.assertAlmostEqual(s.mean, 2.5)
        self.assertAlmostEqual(s.std, np.std([1, 2, 3, 4], ddof=1))
        self.assertAlmostEqual(s.se, s.std / 2.0)
        self.assertEqual(s.n, 4)

    def test_nan_runs_dropped_or_rejected(self):
        s = mean_std_se([1.0, NAN, 3.0])
        self.assertEqual((s.mean, s.n), (2.0, 2))
        with self.assertRaises(ValueError):
            mean_std_se([1.0, NAN], nan_policy="raise")

    def test_insufficient_samples(self):
        s, warned = caught(mean_std_se, [5.0])
        self.assertEqual(s.mean, 5.0)
        self.assertTrue(math.isnan(s.std) and math.isnan(s.se))
        self.assertIn(UndefinedMetricWarning, warned)

    def test_per_task_arrays(self):
        s = mean_std_se(np.array([[1.0, 10.0], [3.0, 30.0]]))
        np.testing.assert_allclose(s.mean, [2.0, 20.0])


class BootstrapTest(unittest.TestCase):
    def test_resamples_complete_runs(self):
        # Each run is (x, -x): a resample of whole runs always has component sum 0; resampling components
        # independently would not.
        x = np.random.default_rng(0).normal(size=12)
        runs = np.stack([x, -x], axis=1)
        ci = bootstrap_metric_ci(runs, statistic=lambda r: float(r.sum(axis=1).mean()), n_resamples=500)
        self.assertEqual((ci.low, ci.high), (0.0, 0.0))

    def test_metric_of_resampled_matrices(self):
        stack = np.stack([EXAMPLE + d for d in (0.0, 5.0, -3.0, 2.0)])
        ci = bootstrap_metric_ci(stack, statistic=lambda Rs: np.mean([average_forgetting(R) for R in Rs]),
                                 n_resamples=200)
        self.assertEqual(ci.estimate, 17.5)  # a constant shift does not change forgetting

    def test_interval_brackets_estimate_and_is_reproducible(self):
        v = np.random.default_rng(1).normal(2.0, 1.0, size=10)
        a = bootstrap_metric_ci(v, seed=7)
        b = bootstrap_metric_ci(v, seed=7)
        self.assertEqual((a.low, a.high), (b.low, b.high))
        self.assertLess(a.low, a.estimate)
        self.assertGreater(a.high, a.estimate)
        self.assertIn("not a certificate", a.interval_kind)

    def test_bca_matches_scipy(self):
        v = np.random.default_rng(2).exponential(size=15)
        ours = bootstrap_metric_ci(v, method="bca", n_resamples=40_000, seed=0)
        ref = stats.bootstrap((v,), np.mean, method="BCa", n_resamples=40_000, random_state=0).confidence_interval
        self.assertAlmostEqual(ours.low, ref.low, delta=0.03)
        self.assertAlmostEqual(ours.high, ref.high, delta=0.03)

    def test_vector_statistics_and_bca_scalar_only(self):
        v = np.random.default_rng(3).normal(size=(10, 3))
        ci = bootstrap_metric_ci(v, n_resamples=300)
        self.assertEqual(np.shape(ci.low), (3,))
        with self.assertRaises(ValueError):
            bootstrap_metric_ci(v, method="bca")

    def test_insufficient_runs_and_nan(self):
        ci, warned = caught(bootstrap_metric_ci, [1.0])
        self.assertTrue(math.isnan(ci.low))
        self.assertIn(UndefinedMetricWarning, warned)
        with self.assertRaises(ValueError):
            bootstrap_metric_ci([1.0, NAN, 2.0])


class PairedTest(unittest.TestCase):
    def test_pairing_removes_shared_seed_variation(self):
        rng = np.random.default_rng(4)
        seed_effect = rng.normal(0.0, 5.0, size=10)
        a = seed_effect + 1.0 + rng.normal(0.0, 0.1, size=10)
        b = seed_effect + rng.normal(0.0, 0.1, size=10)
        seeds = list(range(10))
        paired = paired_bootstrap_difference_ci(a, b, seeds_a=seeds, seeds_b=seeds, n_resamples=2000)
        self.assertGreater(paired.ci.low, 0.5)  # the +1 effect is resolved despite the seed variation
        unpaired_se = math.sqrt(a.var(ddof=1) / 10 + b.var(ddof=1) / 10)
        self.assertLess(paired.ci.high - paired.ci.low, 2 * 1.96 * unpaired_se)

    def test_seed_alignment(self):
        r = paired_bootstrap_difference_ci([1.0, 2.0, 3.0], [30.0, 10.0, 20.0], seeds_a=[0, 1, 2], seeds_b=[2, 0, 1],
                                           n_resamples=100)
        np.testing.assert_allclose(r.differences, [-9.0, -18.0, -27.0])

    def test_unmatched_seeds(self):
        with self.assertRaises(ValueError):
            paired_bootstrap_difference_ci([1.0, 2.0], [1.0, 2.0], seeds_a=[0, 1], seeds_b=[0, 2])
        r, warned = caught(paired_bootstrap_difference_ci, [1.0, 2.0, 5.0], [1.0, 2.0], seeds_a=[0, 1, 9],
                           seeds_b=[0, 1], allow_unmatched=True, n_resamples=100)
        self.assertEqual(r.seeds, (0, 1))
        with self.assertRaises(ValueError):
            paired_bootstrap_difference_ci([1.0, 2.0], [1.0, 2.0], seeds_a=[0, 0], seeds_b=[0, 1])


class MonteCarloTest(unittest.TestCase):
    def test_hoeffding(self):
        x = np.r_[np.ones(60), np.zeros(40)]
        ci = monte_carlo_return_ci(x, return_range=(0.0, 1.0))
        half = math.sqrt(math.log(2 / 0.05) / 200)
        self.assertAlmostEqual(ci.low, 0.6 - half)
        self.assertAlmostEqual(ci.high, 0.6 + half)
        self.assertTrue(ci.finite_sample)

    def test_empirical_bernstein_tighter_for_low_variance(self):
        x = np.full(5000, 0.5) + np.random.default_rng(5).uniform(-0.01, 0.01, 5000)
        eb = monte_carlo_return_ci(x, return_range=(0.0, 1.0), method="empirical_bernstein")
        ho = monte_carlo_return_ci(x, return_range=(0.0, 1.0))
        self.assertLess(eb.high - eb.low, ho.high - ho.low)
        self.assertLess(eb.low, x.mean())

    def test_clipped_to_range_and_range_checked(self):
        ci = monte_carlo_return_ci([1.0, 1.0, 1.0], return_range=(0.0, 1.0))
        self.assertEqual(ci.high, 1.0)
        with self.assertRaises(ValueError):
            monte_carlo_return_ci([2.0], return_range=(0.0, 1.0))
        with self.assertRaises(ValueError):
            monte_carlo_return_ci([0.5])  # Hoeffding needs a range

    def test_normal(self):
        x = np.random.default_rng(6).normal(size=400)
        ci = monte_carlo_return_ci(x, method="normal")
        self.assertFalse(ci.finite_sample)
        self.assertAlmostEqual(ci.high - ci.mean, 1.959964 * x.std(ddof=1) / 20, places=5)


class EpisodeReturnTest(unittest.TestCase):
    def test_ragged_unequal_episode_counts(self):
        nested = [[[[1.0, 3.0], None], [[2.0], [4.0, 6.0, 8.0]]]]
        s = summarize_episode_returns(nested)
        np.testing.assert_array_equal(s.counts[0], [[2, 0], [1, 3]])
        np.testing.assert_allclose(s.mean[0], [[2.0, NAN], [2.0, 6.0]])
        self.assertAlmostEqual(s.standard_error[0, 1, 1], 2.0 / math.sqrt(3))
        self.assertTrue(np.isnan(s.standard_error[0, 1, 0]))  # one episode: no standard error

    def test_nan_padded_array_and_multiple_seeds(self):
        arr = np.full((2, 2, 2, 3), NAN)
        arr[0, :, :, :2] = 1.0
        arr[1, :, :, :3] = 2.0
        s = summarize_episode_returns(arr)
        self.assertEqual(s.mean.shape, (2, 2, 2))
        np.testing.assert_array_equal(s.counts[:, 0, 0], [2, 3])
        np.testing.assert_allclose(s.mean[:, 1, 1], [1.0, 2.0])

    def test_bad_shapes(self):
        with self.assertRaises(ValueError):
            summarize_episode_returns(np.zeros((2, 2, 2)))
        with self.assertRaises(ValueError):
            summarize_episode_returns([[[[1.0]], [[1.0]]]])  # 2 stages x 1 task


if __name__ == "__main__":
    unittest.main()
