"""Verify demand-matched cooling against the same thermal equation used by MPC."""

import unittest

import numpy as np

from .checkpoint import load_policy
from .model import HvacSystemId


class EconomizerTests(unittest.TestCase):
    def setUp(self):
        self.actor = load_policy()
        self.low = np.full(2, 294.1)
        self.high = np.full(2, 296.9)
        self.idle = np.array([297.66, 293.9])
        self.gain = np.full(2, 0.2)
        self.lower = (self.low - self.idle) / self.gain
        self.demand = np.clip(0.0, self.lower, (self.high - self.idle) / self.gain)

    def candidate(self, outside):
        return next(self.actor._economizer_candidates(
            outside, 295.0, self.demand, self.lower, self.low, self.high
        ))

    def test_free_cooling_and_reheat_match_targets(self):
        actor = self.actor
        sat, recirc, peak, damper, air, valve = self.candidate(288.0)
        self.assertEqual(sat, 305.0)
        self.assertTrue(0.0 < recirc < 0.70)
        self.assertAlmostEqual(peak, 1.0)
        self.assertAlmostEqual(damper[0], 1.0)
        supply = recirc * 295.0 + (1.0 - recirc) * 288.0
        intercept = air * supply + valve * actor.WATER * (350.0 - supply)
        result, _ = actor._advance(self.idle, self.idle, self.gain, 0.5, air, intercept)
        np.testing.assert_allclose(result, [self.high[0], self.low[1]])

    def test_hot_weather_equipment_limits(self):
        self.actor.hvac_id = HvacSystemId({
            "min_damper_setting": 0.21, "min_static_pressure": 320.0, "max_recirculation": 0.55
        })
        sat, recirc, peak, damper, air, valve = self.candidate(306.0)
        self.assertAlmostEqual(200.0 * peak ** 2, 320.0)
        self.assertAlmostEqual(recirc, 0.55)
        self.assertAlmostEqual(damper[1], 0.21)
        self.assertTrue(285.0 <= sat < 295.0)
        self.assertAlmostEqual(air[0] * (sat - self.high[0]), self.demand[0])
        self.assertTrue(np.all((0 <= valve) & (valve <= 1)))

    def test_mpc_search_preserves_ablation(self):
        self.actor.ctx_now = True
        args = (288.0, 295.0, self.idle, self.idle, self.gain, self.low, self.high,
                294.0, 297.0, self.demand, self.lower, np.zeros(2, dtype=bool))
        labels = self.actor._build_candidates(*args)[-1]
        self.assertIn("demand_matched", labels)
        self.assertIn("sync_cool", labels)
        self.actor.adaptive_hvac = False
        reference = [label for label in labels if label not in ("sync_cool", "demand_matched")]
        self.assertEqual(self.actor._build_candidates(*args)[-1], reference)
