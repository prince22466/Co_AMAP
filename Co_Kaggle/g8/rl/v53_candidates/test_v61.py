"""Nonvacuous V61 valve transfer, timing and fail-closed regression tests."""

from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

from .harness import load_candidate


class ArrivalRescueTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        m = load_candidate(61)
        cls.module = SimpleNamespace(**m) if isinstance(m, dict) else m

    def setUp(self):
        m = self.module
        self.actor = m.ArrivalRescueActor(None)
        self.unit = {"run": 0, "supply": 0, "recirc": 1}
        self.actor.baseline = SimpleNamespace(
            morning=6.0,
            comfort=(293.0, 298.0),
            building_meta_data={"observation_normalization_metadata": {
                "supply_air_temperature_sensor": {"sample_mean": 290.0, "sample_std": 5.0}
            }},
            _value=lambda obs, i: float(obs[i]) if i is not None and 0 <= i < len(obs) else float("nan"),
        )
        self.current = np.array([290.5, 295.6, 295.8])
        self.idle = np.array([290.45, 295.57, 295.77])
        self.gain = np.array([0.35, 0.2, 0.2])
        self.memory = np.full(3, 0.45)
        self.air = np.ones(3)
        self.valves = np.array([0.10, 0.20, 0.30])
        self.supply = 291.0
        self.tank = 329.0

    def exchange(self, *, tank=None, valves=None, air=None, current=None, idle=None, steps=1):
        return self.actor._v61_exchange(
            self.current if current is None else current, self.idle if idle is None else idle,
            self.gain, self.memory, self.air if air is None else air, self.valves if valves is None else valves,
            self.supply, self.supply, self.tank if tank is None else tank, steps, self.actor.baseline.comfort,
        )

    def test_positive_exchange_preserves_pump_water_and_coil_budget(self):
        revised = self.exchange()
        self.assertIsNotNone(revised)
        self.assertGreater(revised[0], self.valves[0])
        self.assertLess(revised[1], self.valves[1])
        self.assertEqual(revised[2], self.valves[2])
        self.assertAlmostEqual(float(revised.sum()), float(self.valves.sum()), places=12)
        self.assertEqual(revised.max(), self.valves.max())
        self.assertLessEqual(revised[0] - self.valves[0], self.actor.MAX_VALVE_SHIFT)
        # Recheck the same physical cap independently at different water temperatures.
        for tank in (310.0, 329.0, 350.0):
            cap = self.air * (self.actor.DISCHARGE - self.supply)
            scale = self.actor.WATER * (tank - self.supply)
            base_heat = np.minimum(self.valves * scale, cap)
            new_heat = np.minimum(revised * scale, cap)
            self.assertAlmostEqual(float(new_heat.sum()), float(base_heat.sum()), places=12)
            self.assertGreater(new_heat[0], base_heat[0])

    def test_falls_back_when_tank_or_thermal_headroom_is_unknown(self):
        self.assertIsNone(self.exchange(tank=float("nan")))
        self.assertIsNone(self.exchange(air=np.array([0.10, 1.0, 1.0])))
        self.assertIsNone(self.exchange(valves=np.array([0.1, 0, 0.3])))  # only donor would lower peak
        self.assertIsNone(self.exchange(current=np.array([294.0, 293.0, 293.0]),
                                        idle=np.array([294.0, 293.0, 293.0])))

    def test_normalized_and_raw_air_evidence(self):
        self.actor._v61_air_fields[id(self.unit)] = (0, 1)
        flow = 3.0 / self.actor.AIR_RHO_CP
        self.actor._v61_obs = [0.20, flow]
        self.assertAlmostEqual(self.actor._v61_air_evidence(self.unit, self.supply, self.air), 291.0)
        self.actor._v61_obs = [291.0, flow]
        self.assertEqual(self.actor._v61_air_evidence(self.unit, self.supply, self.air), 291.0)
        self.actor._v61_obs = [0.20, 0.0]
        self.assertIsNone(self.actor._v61_air_evidence(self.unit, self.supply, self.air))
        self.actor._v61_obs = [float("nan"), flow]
        self.assertIsNone(self.actor._v61_air_evidence(self.unit, self.supply, self.air))

    def test_dispatch_changes_two_valves_only_and_record_resets(self):
        a = self.actor
        key = id(self.unit)
        a.ctx_soon, a.ctx_hod, a.ctx_people, a.pre_steps = True, 5 + 55 / 60, 0.0, 11
        a.ctx_tank = self.tank
        a.slices[key] = slice(None)
        a.areas[key] = np.full(3, 1 / 3)
        a.response = SimpleNamespace(gain=self.gain, memory=self.memory, steps=24)
        a._v61_air_fields[key] = (0, 1)
        a._v61_obs = [0.20, float(self.air.sum() / a.AIR_RHO_CP)]
        cont = np.array([(self.supply - 295.0) / 10.0, 0.40], dtype=np.float32)
        disc = np.array([1], dtype=np.int32)
        low = np.full(3, 293.0)
        hi = np.full(3, 298.0)
        lower = (low - self.idle) / self.gain
        nominal = (self.air, self.air * self.supply + self.valves * a.WATER * (350.0 - self.supply), self.valves)
        saved = (cont.copy(), disc.copy())
        args = (self.unit, 290.0, self.current, np.ones(3), lower, low, hi, cont, disc)
        with patch.object(self.module.AdaptiveBuildingActor, "dispatch", return_value=nominal):
            eff_air, intercept, revised = a.dispatch(*args)
            self.assertGreater(float(revised[0]), float(self.valves[0]))
            self.assertEqual(a.decisions["v61_arrival_rescue"], 1)
            np.testing.assert_array_equal(eff_air, self.air)
            np.testing.assert_array_equal(cont, saved[0])
            np.testing.assert_array_equal(disc, saved[1])
            self.assertAlmostEqual(float(intercept.sum()), float(nominal[1].sum()), places=10)
            self.assertIs(a.dispatch(*args), nominal)  # one pulse this morning
            a._v61_used.clear()
            a.ctx_now = True
            self.assertIs(a.dispatch(*args), nominal)  # no occupied change
            a.ctx_now = False
            disc[0] = 0
            self.assertIs(a.dispatch(*args), nominal)  # no fan/plant start
            disc[0] = 1
            self.assertIs(a.dispatch(*args, flush_only=True), nominal)  # no flush change
        a._v61_used.add(key)
        a.reset()
        self.assertEqual(a._v61_used, set())
        self.assertEqual(a._v61_air_fields, {})
        self.assertIsNone(a._v61_obs)
