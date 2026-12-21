"""Model and gate tests for V60; these do not measure simulator score."""
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

from .harness import load_candidate


class SameServiceTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        space = load_candidate(60)
        cls.Actor = space["SameServiceActor"] if isinstance(space, dict) else space.SameServiceActor
        cls.Parent = cls.Actor.__mro__[1]
        cls.Equipment = cls.Parent.__init__.__globals__["HvacSystemId"]

    def alternative(self, actor=None, **changes):
        a = actor if actor is not None else self.Actor(None)
        args = {
            "pressure_cmd": float(np.float32(-0.60)),
            "recirc_cmd": float(np.float32(0.40)),
            "supply_cmd": -0.5,
            "damper_cmd": np.array([-.10, .20], dtype=np.float32),
            "valves": np.array([.50, .40]),
            "current": np.array([299., 300.]),
            "weights_area": np.array([.55, .45]),
            "outside": 305.0,
            "min_pressure": 200.0,
            "min_damper": 0.10,
            "max_recirc": 0.70,
            "max_flow": 18.5,
            "prices": (.16, .088),
        }
        args.update(changes)
        if "incumbent_air" not in args:
            args["incumbent_air"] = self.air(a, args["pressure_cmd"], args["damper_cmd"])
        return a, args, a._v60_alternative(**args)

    def air(self, a, pressure_cmd, damper_cmd):
        pressure = 1000. * (1. + pressure_cmd)
        opening = .5 * (1. + np.asarray(damper_cmd, dtype=float))
        return a.AIR * np.sqrt(pressure / 200.) * opening

    def test_lower_pressure_reproduces_room_flow_and_preserves_outdoor_air(self):
        a, b, result = self.alternative()
        self.assertIsNotNone(result)
        pressure, damper = result
        self.assertLess(pressure, b["pressure_cmd"])
        before = self.air(a, b["pressure_cmd"], b["damper_cmd"])
        after = self.air(a, pressure, damper)
        np.testing.assert_allclose(before, after, rtol=0., atol=a.V60_AIR_TOL)
        self.assertTrue(np.all(after >= before - 1e-12))

    def test_full_open_room_abstains_instead_of_changing_mixing(self):
        # The old mixing branch accepted r=0.675 from r=0.70 here.
        # At a true return of 294.2 K, after lagged forecasts of 295.5–296 K,
        # that would lower actual supply from 289.0 K to 288.61 K.
        a, b, result = self.alternative(
            outside=277., supply_cmd=-.60, current=np.array([295.5, 296.]),
            damper_cmd=np.array([.3, 1.], dtype=np.float32),
        )
        self.assertIsNone(result)

    def test_configured_floors_and_decoded_incumbent_mismatch(self):
        a, b, result = self.alternative(min_pressure=390.)
        self.assertIsNotNone(result)
        pressure, damper = result
        self.assertGreaterEqual(1000. * (1. + pressure), 390.)
        before = self.air(a, b["pressure_cmd"], b["damper_cmd"])
        np.testing.assert_allclose(before, self.air(a, pressure, damper), rtol=0., atol=a.V60_AIR_TOL)
        self.assertIsNone(self.alternative(a, min_damper=0.5)[2])
        self.assertIsNone(self.alternative(a, min_pressure=450.)[2])
        self.assertIsNone(self.alternative(a, incumbent_air=np.array([.4, .4]))[2])

    def test_fail_closed_if_no_economic_room_flow_or_supply_headroom(self):
        a = self.Actor(None)
        full_open = np.array([.3, 1.], dtype=np.float32)
        for changes in (
            dict(damper_cmd=full_open),
            dict(damper_cmd=full_open, outside=275., supply_cmd=-.30),
            dict(current=np.array([float("nan"), 300.])),
            dict(max_flow=.10),
            dict(prices=(0.0, .08)),
        ):
            with self.subTest(changes=changes):
                self.assertIsNone(self.alternative(a, **changes)[2])

    def test_observed_running_pressure_is_a_conservative_floor_bound(self):
        a = self.Actor(None)
        a.baseline = SimpleNamespace(
            building_meta_data={"observation_normalization_metadata": {}},
            fields={"ahs_ahu_7_supply_air_static_pressure_sensor": 0,
                    "ahs_ahu_7_outside_air_temperature_sensor": 1,
                    "ahs_ahu_1_supply_air_static_pressure_sensor": 2},
            _value=lambda obs, k: float(obs[k]),
        )
        a._cur_ahu_idx = 0
        for reading, expected in ((0.0, None), (400.0, 400.001),
                                  (200.0, 200.001), (600.0, 200.001)):
            a._v60_observation = [reading, 270.0, 100.0]
            if expected is None:
                self.assertIsNone(a._v60_pressure_floor({"outdoor": 1}))
            else:
                self.assertAlmostEqual(a._v60_pressure_floor({"outdoor": 1}), expected)
        a.reset()
        self.assertEqual(a._v60_pressure_upper, {})

    def test_dispatch_runs_v53_once_and_changes_only_allocation(self):
        unit = {"run": 0, "pressure": 0, "recirc": 1, "supply": 2,
                "zones": [{"damper": 3, "valve": 5}, {"damper": 4, "valve": 6}]}
        initial = np.array([-.60, .40, -.50, -.10, .20, .30, -.10, 1., .50], dtype=np.float32)
        for same_service, label in ((True, "sat_289"), (False, "sat_289"),
                                    (True, "emergency_tail_safe")):
            with self.subTest(same_service=same_service, label=label):
                a = self.Actor(None, same_service=same_service)
                a.baseline = SimpleNamespace(building_meta_data={"min_static_pressure": 200.0})
                a.ctx_now = True
                a.ctx_hod = 12.0
                a.slices[id(unit)] = slice(0, 2)
                a.areas[id(unit)] = np.array([.55, .45])
                a.hvac_id = self.Equipment()
                a._cur_ahu_idx = 0
                result = (self.air(a, float(initial[0]), initial[3:5]), np.array([.5, .4]),
                          np.array([.5, .4]))

                def incumbent(*args, **kwargs):
                    continuous, discrete = args[-2:]
                    continuous[:] = initial
                    discrete[0] = 1
                    a.decisions[label] = 1
                    return result

                continuous = np.empty_like(initial)
                discrete = np.zeros(2, dtype=np.int32)
                t = np.array([299., 300.])
                with patch.object(self.Parent, "dispatch", side_effect=incumbent) as dispatch:
                    got = a.dispatch(unit, 305., t, t, t, t, t, continuous, discrete)
                dispatch.assert_called_once()
                self.assertIs(got, result)
                np.testing.assert_array_equal(discrete, [1, 0])
                np.testing.assert_array_equal(continuous[[1, 2, 5, 6, 7, 8]], initial[[1, 2, 5, 6, 7, 8]])
                if same_service and label != "emergency_tail_safe":
                    self.assertLess(continuous[0], initial[0])
                    self.assertEqual(a.decisions["v60_same_service"], 1)
                else:
                    np.testing.assert_array_equal(continuous, initial)
                    self.assertNotIn("v60_same_service", a.decisions)
