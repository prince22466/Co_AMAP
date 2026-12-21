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

    def _paired_gate(
        self, *, low_power=True, low_carbon=True, safe=True, settled=True,
        shortage=True, no_more_water=True, args=None,
    ):
        energy = np.asarray([[10.0] * 4, [9.0 if low_power else 10.1] * 4])
        carbon = np.asarray([[8.0] * 4, [7.0 if low_carbon else 8.1] * 4])
        dev = np.zeros((2, 4, self.a.horizon, 1))
        terminal = np.zeros((2, 4, 1))
        # One adverse corner must reject, even if the other corners improve.
        dev[1, 3, 2, 0] = 0.1 if not safe else 0.0
        terminal[1, 3, 0] = 0.1 if not settled else 0.0
        missing_heat = np.full((2, 4), 0.2 if shortage else 0.0)
        valid = np.ones(2, dtype=bool)
        water = np.full((2, 4, self.a.horizon, 1), 0.1)
        if not no_more_water:
            water[1, 3, 5, 0] = 0.11
        with patch.object(self.original_type, "_rollout_score", return_value=self.nominal_costs):
            with patch.object(self.a, "_v62_forecast", return_value=(energy, carbon, dev, terminal, missing_heat, valid, water)):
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
        for failure in ("low_power", "low_carbon", "safe", "settled", "shortage", "no_more_water"):
            with self.subTest(failure=failure):
                np.testing.assert_array_equal(self._paired_gate(**{failure: False}), self.nominal_costs)

    def test_do_not_remove_outdoor_air_or_shut_off_heat(self):
        less_air = list(self.args)
        less_air[2] = np.array([0.70, 0.75])
        no_heat = list(self.args)
        no_heat[5] = np.array([[0.10], [0.0]])
        for case in (less_air, no_heat):
            np.testing.assert_array_equal(self._paired_gate(args=case), self.nominal_costs)

    def test_never_increase_any_room_valve_or_change_peak(self):
        more = list(self.args)
        more[5] = np.array([[0.10], [0.11]])
        changed_peak = list(self.args)
        changed_peak[5] = np.array([[0.10], [0.09]])
        for case in (more, changed_peak):
            np.testing.assert_array_equal(self._paired_gate(args=case), self.nominal_costs)

    def test_cold_water_limits_discharge_and_does_not_discount_gas(self):
        a = self.a
        air, supply, valve = np.array([0.05, 0.50]), np.array([295.0, 295.0]), np.array([1.0, 0.05])
        delivered, nominal, billed = a._v62_coil_rates(air, supply, 307.0, valve)
        np.testing.assert_allclose(supply[0] + delivered[0] / air[0], 307.0)
        self.assertAlmostEqual(supply[0] + nominal[0] / air[0], a.DISCHARGE)
        self.assertTrue(np.all(delivered < nominal))
        self.assertTrue(np.all(billed >= nominal))
        np.testing.assert_allclose(billed, delivered + valve * a.WATER * (350.0 - 307.0))

    def test_previously_admitted_real_menu_water_increase_is_rejected(self):
        # Earlier V62 chose sync_heat_6.5 in this synthetic trace, despite
        # raising both valves and the AHU's peak reheat request over V53.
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
        oversupplied = labels.index("sync_heat_6.5")
        self.assertEqual(labels[baseline], "sync_heat_3.0")
        self.assertTrue(np.all(valves[oversupplied] > valves[baseline]))
        a.decisions.clear()
        rejected = a._rollout_score(*args)
        self.assertEqual(a._v62_incumbent(rejected), baseline)
        self.assertNotIn("v62_cold_tank_rerank", a.decisions)

    def test_numeric_same_water_fan_trim_can_pass_unmocked(self):
        # Both supplied menu entries can deliver this airflow with a damper
        # opening <= 1. They differ only in peak fan pressure.
        a = self.a
        a.ctx_hod = 8.0
        args = list(self.args)
        args[3] = np.array([1.5, 1.0])
        args[4] = np.full((2, 1), 0.75)
        args[5] = np.full((2, 1), 0.04)
        args[8] = args[9] = np.array([293.0])
        original = self.original_type._rollout_score(a, *args)
        self.assertEqual(a._v62_incumbent(original), 0)
        self.assertEqual(a._v62_incumbent(a._rollout_score(*args)), 1)
        energy, carbon, dev, terminal, _, _, water = a._v62_forecast(a._v62_tank_path(), *args[:18])
        np.testing.assert_array_equal(water[1], water[0])
        np.testing.assert_array_equal(dev[1], dev[0])
        np.testing.assert_array_equal(terminal[1], terminal[0])
        self.assertTrue(np.all(energy[1] < energy[0]))
        self.assertTrue(np.all(carbon[1] < carbon[0]))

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
