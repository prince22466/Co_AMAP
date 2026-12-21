"""Contract and paired-model tests for the V62 overlay (no simulator scores)."""
import unittest
from unittest.mock import patch

import numpy as np

from .harness import load_candidate


class V62Tests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        ns = load_candidate(62)
        member = ns.__getitem__ if isinstance(ns, dict) else lambda key: getattr(ns, key)
        cls.actor_type = member("TankAwareHeatingActor")
        cls.original_type = member("AdaptiveBuildingActor")
        cls.plant_type = member("HvacSystemId")

    def setUp(self):
        a = self.actor_type(parent=None)
        a.ctx_now = a.ctx_soon = True
        a.ctx_people = 2.0
        a.ctx_tank = 320.0
        a.ctx_hod = 9.0
        a.instant_boiler = False
        a.hvac_id = self.plant_type()
        a.hvac_id.rate_obs_count = 4
        a.hvac_id.boiler_heat_rate = 0.6
        a._cur_ahu_idx = 0
        self.a = a
        self.args = (
            np.array([True, True]), np.array([305.0, 305.0]), np.array([0.7, 0.7]),
            np.array([1.3, 1.0]), np.array([[0.7], [0.7]]), np.array([[0.10], [0.10]]),
            265.0, np.array([1.0]), np.array([291.0]), np.array([291.0]),
            np.array([0.15]), np.array([0.25]), 293.0, 297.0, np.array([293.05]),
            np.array([296.95]), np.array([0.03]), np.array([False]),
            np.full(a.horizon, 0.001), np.full(a.horizon, 0.002),
            np.ones(a.horizon + 1, dtype=bool), 0.0, 0.0, 0.0,
        )
        self.nominal_costs = np.array([0.02, 0.03])

    def _forecast_replay(self, tanks):
        return self.a._v62_forecast(tanks, *self.args[:18])

    def _paired_gate(self, *, low_power=True, low_carbon=True, safe=True, settled=True, shortage=True, args=None):
        energy = np.asarray([[10.0] * 4, [9.0 if low_power else 10.1] * 4])
        carbon = np.asarray([[8.0] * 4, [7.0 if low_carbon else 8.1] * 4])
        dev = np.zeros((2, 4, self.a.horizon, 1))
        terminal = np.zeros((2, 4, 1))
        # One adverse corner must reject, even if the other corners improve.
        dev[1, 3, 2, 0] = 0.1 if not safe else 0.0
        terminal[1, 3, 0] = 0.1 if not settled else 0.0
        missing_heat = np.full((2, 4), 0.2 if shortage else 0.0)
        valid = np.ones(2, dtype=bool)
        with patch.object(self.original_type, "_rollout_score", return_value=self.nominal_costs):
            with patch.object(self.a, "_v62_forecast", return_value=(energy, carbon, dev, terminal, missing_heat, valid)):
                return self.a._rollout_score(*(self.args if args is None else args))

    def test_tank_forecast_changes_availability_and_retains_v53_command_function(self):
        cold = self.a._v62_tank_path()
        self.assertEqual(cold.shape, (self.a.horizon, 4))
        self.assertTrue(np.all(cold[:, :2] <= self.a.ctx_tank))
        self.assertTrue(np.all(cold[0, 2:] == self.a.ctx_tank))
        low = self._forecast_replay(cold)
        nominal = self._forecast_replay(np.full_like(cold, 350.0))
        self.assertTrue(np.all(low[4] > 0.1))
        np.testing.assert_array_equal(nominal[4], 0.0)
        self.assertGreater(float(low[2][:, :, 0].mean()), float(nominal[2][:, :, 0].mean()))
        self.assertIs(self.actor_type.dispatch, self.original_type.dispatch)
        self.assertIs(self.actor_type._water_supply_command, self.original_type._water_supply_command)

    def test_paired_model_gate_can_nominate_an_existing_option(self):
        out = self._paired_gate()
        self.assertEqual(self.a._v62_incumbent(out), 1)
        self.assertEqual(self.a.decisions["v62_cold_tank_rerank"], 1)

    def test_any_unfavorable_dimension_leaves_v53_scores_unchanged(self):
        for failure in ("low_power", "low_carbon", "safe", "settled", "shortage"):
            with self.subTest(failure=failure):
                np.testing.assert_array_equal(self._paired_gate(**{failure: False}), self.nominal_costs)

    def test_do_not_remove_outdoor_air_or_shut_off_heat(self):
        less_air = list(self.args)
        less_air[2] = np.array([0.70, 0.75])
        no_heat = list(self.args)
        no_heat[5] = np.array([[0.10], [0.0]])
        for case in (less_air, no_heat):
            np.testing.assert_array_equal(self._paired_gate(args=case), self.nominal_costs)

    def test_numeric_v53_menu_can_rerank_without_mocking_the_forecast(self):
        # A known-answer synthetic two-room trace, not a simulator score.
        a = self.a
        a.ctx_people = 5.0
        a.ctx_hod = 10.0
        a.ctx_tank = 334.9615105544501
        outside = 267.3666364774048
        area = np.array([0.5, 0.5])
        current = np.array([293.1968954239995, 292.8836929299019])
        idle = np.array([293.37523793714536, 292.9204437219516])
        gain = np.array([0.5519658948982444, 0.5528593635148784])
        mem = np.array([0.28007562182190093, 0.3856118822117121])
        low, high = np.full(2, 293.04), np.full(2, 296.95)
        vacant = np.zeros(2, dtype=bool)
        lower, upper = (low - idle) / gain, (high - idle) / gain
        demand = np.clip(0.0, lower, upper)
        run, sat, recirc, peak, _, air, valves, labels = a._build_candidates(
            outside, area @ current, current, idle, gain, low, high,
            293.0, 297.0, demand, lower, vacant,
        )
        args = (
            run, sat, recirc, peak, air, valves, outside, area, current, idle,
            gain, mem, 293.0, 297.0, low, high, np.full(2, 0.05), vacant,
            *a._step_weights(a.horizon, True, True),
        )
        baseline = a._v62_incumbent(self.original_type._rollout_score(a, *args))
        picked = a._v62_incumbent(a._rollout_score(*args))
        self.assertEqual(labels[baseline], "sync_heat_3.0")
        self.assertEqual(labels[picked], "sync_heat_6.5")
        energy, carbon, dev, terminal, _, _ = a._v62_forecast(a._v62_tank_path(), *args[:18])
        self.assertTrue(np.all(energy[picked] < energy[baseline]))
        self.assertTrue(np.all(carbon[picked] < carbon[baseline]))
        self.assertTrue(np.all(dev[picked] <= dev[baseline] + a.EPS))
        self.assertTrue(np.all(terminal[picked] <= terminal[baseline] + a.EPS))

    def test_tank_or_occupancy_unavailable_and_disabled_use_v53_exactly(self):
        for field, value in (
            ("ctx_now", False), ("ctx_people", float("nan")), ("ctx_tank", 349.0),
            ("ctx_tank", float("nan")), ("instant_boiler", True),
            ("tank_aware_enabled", False),
        ):
            with self.subTest(field=field, value=value):
                a = self.a
                prior = getattr(a, field)
                setattr(a, field, value)
                expected = self.original_type._rollout_score(a, *self.args)
                actual = a._rollout_score(*self.args)
                setattr(a, field, prior)
                np.testing.assert_array_equal(actual, expected)


if __name__ == "__main__":
    unittest.main()
