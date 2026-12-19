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


if __name__ == "__main__":
    unittest.main(verbosity=2)
