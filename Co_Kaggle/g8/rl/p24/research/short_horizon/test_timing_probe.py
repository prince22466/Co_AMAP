"""Small deterministic tests for sequence comparison and hard constraints."""
import unittest
from collections import Counter
import numpy as np
from timing_probe import predict_schedule, HORIZON


def fixture():
    rng = np.random.default_rng(216)
    for _ in range(5):
        g = rng.uniform(.25, .55, 7)
        memory = rng.uniform(.43, .58, 7)
        x = rng.uniform(296.8, 297.8, 7)
        free = x + rng.uniform(.03, .38, 7)
    aunit = .764
    required = np.maximum(0,(free - 297.90) / (g * (297.90-285.0)))
    peak = max(1.0, required.max() / aunit)
    flow = np.maximum(0.10*aunit*peak, required)
    base = dict(
        x=x, free=free, gain=g, memory=memory, sigma=np.full(7, .05), area=np.ones(7) / 7,
        outdoor=315.0, low=294.5, high=298.0, baseline_air=flow,
        baseline_intercept=285.0*flow, baseline_peak=peak, baseline_sat=285.,
        baseline_rec=.70, air_per_peak=aunit, air_rho_cp=1.2072, min_peak=1.0,
        min_damper=.10, max_flow=18.5, rec=.70, sat=285., cop=3.5, fan_eff=.90,
        loss_per_kw=np.ones((HORIZON,2)) * .0005,
    )
    return base


class TimingTests(unittest.TestCase):
    def test_selects_sequence_and_projects_first_action(self):
        plan, reason = predict_schedule(**fixture())
        self.assertEqual(reason, "eligible")
        (run, peak, damp, air, intercept), i, run_count, ref_count, saving = plan
        self.assertTrue(run)
        self.assertEqual(i, 4)
        self.assertEqual((run_count, ref_count), (6, 7))
        self.assertGreater(saving, .19)
        self.assertGreaterEqual(peak, 1.0)
        self.assertTrue(np.all(damp >= .10))
        self.assertTrue(np.all(damp <= 1.0))
        np.testing.assert_allclose(intercept, 285.0 * air)

    def test_distinguishes_total_flow_guard(self):
        a = fixture()
        a["max_flow"] = .001
        diag = Counter()
        plan, reason = predict_schedule(**a, diag=diag)
        self.assertIsNone(plan)
        self.assertEqual(reason, "band_or_flow")
        self.assertGreater(diag["any_total_flow_reject"], 0)

    def test_rejects_all_explicit_coasts_if_warm(self):
        a = fixture()
        a["free"] += 4.0
        diag = Counter()
        plan, _ = predict_schedule(**a, diag=diag)
        self.assertIsNone(plan)
        self.assertGreater(diag["first_hot_reject"], 0)


if __name__ == "__main__":
    unittest.main()
