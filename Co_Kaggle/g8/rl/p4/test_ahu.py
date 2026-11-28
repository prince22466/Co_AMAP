import unittest
from unittest.mock import Mock

import numpy as np

from .ahu import AdaptiveSAT, FlowReset, reset_group


class TestAhu(unittest.TestCase):
    def test_conserve_flow_with_pressure_and_damper_floors(self):
        rng = np.random.default_rng(42)
        for _ in range(500):
            p = rng.uniform(200, 2000)
            d = rng.uniform(0, 1, rng.integers(1, 22))
            q, a = reset_group(p, d, headroom=.98, strength=1.0, minimum=200.0)
            self.assertTrue(200 <= q <= p)
            self.assertTrue(np.all((0 <= a) & (a <= 1)))
            np.testing.assert_allclose(np.maximum(a, .1) * q**.5,
                                       np.maximum(d, .1) * p**.5,
                                       rtol=1e-12, atol=1e-12)

    def test_skip_off_handler_and_respect_cold_zone(self):
        base = Mock()
        zones = [{"damper": 2}]
        base.ahus = [{"supply": 0, "pressure": 1, "run": 0, "zones": zones},
                     {"supply": 3, "pressure": 4, "run": 1, "zones": [{"damper": 5}]}]
        command = {"continuous_action": np.array([0, 0, -.6, 0, 0, -.6], dtype=np.float32),
                   "discrete_action": np.array([1, 0], dtype=np.int32)}
        base.MIN_FAN_PRESSURE_PA = 200.0
        base._read_zone.return_value = {"heating_error_k": 0.6, "cooling_error_k": 2.0}
        result = FlowReset(AdaptiveSAT()).apply(base, None, command)
        np.testing.assert_array_equal(result["continuous_action"][[0, 3, 4, 5]],
                                      command["continuous_action"][[0, 3, 4, 5]])
        self.assertAlmostEqual(float(result["continuous_action"][1]), -0.8)
        self.assertIs(result["discrete_action"], command["discrete_action"])
        self.assertEqual(command["continuous_action"][1], 0.0)

    def test_adaptive_uses_per_unit_cooling_error(self):
        base = Mock()
        base.ahus = [{"supply": i, "run": i, "zones": [i]} for i in range(2)]
        base._read_zone.side_effect = [{"heating_error_k": 0, "cooling_error_k": 0.2},
                                       {"heating_error_k": 0, "cooling_error_k": 2.0}]
        command = {"continuous_action": np.array([0, 0], dtype=np.float32),
                   "discrete_action": np.array([1, 1], dtype=np.int32)}
        result = AdaptiveSAT().apply(base, None, command)
        np.testing.assert_allclose(result["continuous_action"], [-.23, -.5])

    def test_internal_target_does_not_mutate_observations_or_leak(self):
        base = Mock()
        base.fields = {"comfort_mode_now": 0}
        base._value.side_effect = lambda obs, i: obs[i] if i is not None else float("nan")
        obs = np.array([1.0, 294.0, 298.0])
        original = lambda *_: {"temperature_k": 297.8, "heating_error_k": 0, "cooling_error_k": 0}
        base._read_zone = original
        nominal = object()

        def build(values):
            self.assertAlmostEqual(base._read_zone(values, {"low": 1, "high": 2}, (294, 298))
                                   ["cooling_error_k"], .65)
            return nominal

        base.get_action.side_effect = build
        self.assertIs(AdaptiveSAT(2, 4, .85, "temperate")._plan(base, obs, None), nominal)
        self.assertIs(base._read_zone, original)
        np.testing.assert_array_equal(obs, [1.0, 294.0, 298.0])

    def test_parameters_reject_unsafe_ranges(self):
        for kwargs in ({"base": -1}, {"high": 7}, {"margin": float("nan")},
                       {"mode": "unknown"}):
            with self.assertRaises(ValueError):
                AdaptiveSAT(**kwargs)
        with self.assertRaises(ValueError):
            FlowReset(AdaptiveSAT(), headroom=0.0)


if __name__ == "__main__":
    unittest.main()
