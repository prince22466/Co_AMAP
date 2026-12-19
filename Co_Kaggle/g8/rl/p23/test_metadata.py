"""Equipment limits apply to active units only, including emergency and fallback paths."""

import unittest
import numpy as np

from ..p8.test_p8 import base
from .checkpoint import load_policy
from .model import HvacSystemId


class MetadataTests(unittest.TestCase):
    def test_partial_or_malformed_metadata(self):
        equipment = HvacSystemId({
            "is_ashp": False, "min_static_pressure": None, "min_damper_setting": "bad",
            "max_recirculation": float("nan"), "boiler_heating_rate": float("inf"),
        })
        self.assertFalse(equipment.is_ashp)
        self.assertFalse(equipment.custom_limits)
        self.assertEqual(equipment.boiler_heat_rate, equipment.DEFAULT_HEAT_RATE_K)
        self.assertTrue(HvacSystemId({"is_ashp": True}).is_ashp)
        self.assertTrue(HvacSystemId({"heat_source": "air-source heat pump"}).is_ashp)

    def test_limits_and_predicted_flow(self):
        for mpc, temp in [(False, 293.0), (True, 293.0), (True, 284.0)]:
            with self.subTest(mpc=mpc, temp=temp):
                b = base()
                b.building_meta_data = {
                    "min_static_pressure": 450, "min_damper_setting": 0.30,
                    "max_recirculation": 0.45,
                }
                actor = load_policy(mpc_enabled=mpc)
                action = actor.apply(b, [1, 1, temp, 295, 270], {})
                self.assertEqual(action["discrete_action"][0], 1)
                u = action["continuous_action"]
                self.assertGreaterEqual(u[0], -0.550001)
                self.assertLessEqual(u[6], -0.099999)
                self.assertTrue(np.all(u[[2, 4]] >= -0.400001))
                flow = actor.AIR * np.sqrt(5 * (1 + u[0])) * (1 + u[[2, 4]]) / 2
                np.testing.assert_allclose(actor.response.pending[1], flow, rtol=1e-6)
