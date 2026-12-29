"""CPU-only window aggregation tests; does not require PyTorch."""

import importlib.util
import json
import math
from pathlib import Path
import unittest

spec = importlib.util.spec_from_file_location("dla_metrics", Path(__file__).resolve().parents[1] / "distillm/dla_metrics.py")
metrics = importlib.util.module_from_spec(spec)
spec.loader.exec_module(metrics)


class DLAWindowTests(unittest.TestCase):
    def test_pooled_gradients_not_mean_of_ratios(self):
        window = metrics.DLAWindow(1000.)
        # Two rank-reduced microbatches, with differently sized token sets.
        window.add(1., .001, 2, 8., .000002, .004)
        window.add(2., .003, 6, 24., .000006, -.004)
        log = window.summary()
        self.assertEqual(log["micro_batches_per_rank"], 2)
        self.assertEqual(log["supervised_tokens"], 8)
        self.assertEqual(log["dla_fkl"], 1.5)
        self.assertAlmostEqual(log["dla_weighted_geo"], 2.)
        self.assertAlmostEqual(log["dla_loss_ratio"], 2. / 1.5)
        self.assertAlmostEqual(log["dla_grad_fkl_rms"], 2.)
        self.assertAlmostEqual(log["dla_grad_geo_rms"], .001)
        self.assertAlmostEqual(log["dla_grad_weighted_geo_rms"], 1.)
        self.assertAlmostEqual(log["dla_grad_ratio"], .5)
        self.assertAlmostEqual(log["dla_grad_cosine"], 0.)
        self.assertAlmostEqual(log["dla_grad_kd_rms"], math.sqrt(5.))

    def test_conflicting_gradients(self):
        window = metrics.DLAWindow(2.)
        window.add(1., .5, 1, 4., 1., -2.)
        log = window.summary()
        self.assertEqual(log["dla_grad_cosine"], -1.)
        self.assertEqual(log["dla_grad_ratio"], 1.)
        self.assertEqual(log["dla_grad_kd_rms"], 0.)

    def test_beta_zero(self):
        window = metrics.DLAWindow(0.)
        window.add(1., 0., 4, 4., 0., 0.)
        log = window.summary()
        self.assertIsNone(log["dla_geo"])
        self.assertIsNone(log["dla_grad_geo_rms"])
        self.assertIsNone(log["dla_grad_cosine"])
        self.assertEqual(log["dla_grad_ratio"], 0.)
        self.assertEqual(log["dla_grad_kd_rms"], 1.)

    def test_empty_tokens_and_nonfinite_values_are_json_safe(self):
        window = metrics.DLAWindow(1000.)
        with self.assertRaises(ValueError):
            window.summary()
        window.add(0., 0., 0, 0., 0., 0.)
        log = window.summary()
        self.assertIsNone(log["dla_grad_ratio"])
        self.assertIsNone(log["dla_grad_cosine"])
        json.dumps(log, allow_nan=False)
        window.add(float("nan"), .001, 10, float("nan"), 1., float("nan"))
        log = window.summary()
        self.assertIsNone(log["dla_fkl"])
        self.assertIsNone(log["dla_grad_fkl_rms"])
        json.dumps(log, allow_nan=False)


class GMDWindowTests(unittest.TestCase):
    def test_token_weighted_diagnostics_and_sigma_range(self):
        window = metrics.GMDWindow(8)
        window.add([2, 1., 2., 3., 2., .4, .8, 0, 0, 8.], .01)
        window.add([6, 7., 6., 9., 2., 1.2, 1.6, 1, 0, 24.], .02)
        log = window.summary()
        self.assertEqual(log["supervised_tokens"], 8)
        self.assertEqual(log["gmd_loss"], 1.)
        self.assertEqual(log["gmd_discrete_fkl"], 1.5)
        self.assertAlmostEqual(log["gmd_mc_variance"], .2)
        self.assertEqual(log["gmd_negative_fraction"], .125)
        self.assertEqual(log["gmd_grad_kd_rms"], 2.)
        self.assertEqual(log["gmd_sigma_min"], .01)
        self.assertEqual(log["gmd_sigma_max"], .02)
        self.assertAlmostEqual(log["gmd_sigma_mean"], .0175)
        self.assertAlmostEqual(log["gmd_geometry_ratio"], 4/12)
        self.assertAlmostEqual(log["gmd_sigma_p50"], .02)
        json.dumps(log, allow_nan=False)

    def test_adaptive_pooled_bandwidths_with_uneven_rank_counts(self):
        window = metrics.GMDWindow(16)
        # Rank-local sigmas only, while stats + fallback count are global.
        window.add([4, 1, 1, 2, 1, .4, .8, 0, 0, 4], [.01], 1)
        window.add([2, 1, 1, 2, 1, .4, .8, 0, 0, 2], [.03], 0)
        log = window.summary([.01, .03, .02, .04, .05, .06])
        self.assertAlmostEqual(log["gmd_sigma_mean"], .035)
        self.assertAlmostEqual(log["gmd_sigma_p10"], .015)
        self.assertAlmostEqual(log["gmd_sigma_p50"], .035)
        self.assertAlmostEqual(log["gmd_sigma_p90"], .055)
        self.assertAlmostEqual(log["gmd_sigma_std"], math.sqrt(35/12)*.01)
        self.assertAlmostEqual(log["gmd_sigma_fallback_fraction"], 1/6)
        self.assertEqual(log["gmd_sigma_fallback_count"], 1)
        self.assertAlmostEqual(log["gmd_geometry_ratio"], .5)
        with self.assertRaises(ValueError):
            window.summary()

    def test_kl_weight_diagnostics_pool_over_micro_batches(self):
        omega, kl = [0., .2, .6, 1.], [.1, .5, .4, 2.]
        def sums(w, k):
            return [len(w), sum(w), sum(x*x for x in w), sum(k), sum(x*x for x in k),
                    sum(x*y for x, y in zip(w, k)), sum(x > .5 for x in w)]
        window = metrics.GMDWindow(8)
        window.add([1.] + [0.]*9, .1, 0, sums(omega[:1], kl[:1]))
        window.add([3.] + [0.]*9, .1, 0, sums(omega[1:], kl[1:]))
        out = window.summary()
        mean = lambda x: sum(x)/len(x)
        cov = lambda x, y: mean([(a-mean(x))*(b-mean(y)) for a, b in zip(x, y)])
        self.assertAlmostEqual(out["gmd_omega_mean"], .45)
        self.assertAlmostEqual(out["gmd_omega_std"], math.sqrt(cov(omega, omega)))
        self.assertAlmostEqual(out["gmd_omega_high_fraction"], .5)
        self.assertAlmostEqual(out["gmd_omega_kl_corr"], cov(omega, kl)/math.sqrt(cov(omega, omega)*cov(kl, kl)))
        # Without weighting nothing is added; undefined values are null.
        plain, empty = metrics.GMDWindow(8), metrics.GMDWindow(8)
        plain.add([1.] + [0.]*9, .1)
        self.assertNotIn("gmd_omega_mean", plain.summary())
        empty.add([0.]*10, .1, 0, [0.]*7)
        self.assertIsNone(empty.summary()["gmd_omega_mean"])
        self.assertIsNone(empty.summary()["gmd_omega_kl_corr"])

    def test_empty_and_support_mismatch_are_json_safe(self):
        window = metrics.GMDWindow(1)
        window.add([0.] * 10, .01)
        self.assertIsNone(window.summary()["gmd_loss"])
        window.add([1, .2, .2, float("inf"), float("inf"), 0, 0, 0, 1, .1], .01)
        log = window.summary()
        self.assertEqual(log["gmd_support_mismatch_contexts"], 1)
        self.assertIsNone(log["gmd_discrete_fkl"])
        self.assertIsNone(log["gmd_mc_variance"])
        json.dumps(log, allow_nan=False)


if __name__ == "__main__":
    unittest.main(verbosity=2)
