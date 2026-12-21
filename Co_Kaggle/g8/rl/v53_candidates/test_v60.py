"""Model and gate tests for V60; these do not measure simulator score."""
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
        return a, args, a._v60_alternative(**args)

    def air(self, a, pressure_cmd, damper_cmd):
        pressure = 1000. * (1. + pressure_cmd)
        opening = .5 * (1. + np.asarray(damper_cmd, dtype=float))
        return a.AIR * np.sqrt(pressure / 200.) * opening

    def test_lower_pressure_reproduces_room_flow_and_preserves_outdoor_air(self):
        a, b, result = self.alternative()
        self.assertIsNotNone(result)
        pressure, recirc, damper = result
        self.assertLess(pressure, b["pressure_cmd"])
        self.assertEqual(recirc, b["recirc_cmd"])
        before = self.air(a, b["pressure_cmd"], b["damper_cmd"])
        after = self.air(a, pressure, damper)
        np.testing.assert_allclose(before, after, rtol=0., atol=a.V60_AIR_TOL)
        self.assertTrue(np.all(after >= before - 1e-12))

    def test_fully_open_economizer_path_has_equal_supply_in_both_corners(self):
        a, b, result = self.alternative(
            outside=280., supply_cmd=-1.0, damper_cmd=np.array([.3, 1.], dtype=np.float32))
        self.assertIsNotNone(result)
        pressure, recirc, damper = result
        self.assertEqual(pressure, b["pressure_cmd"])  # no pressure headroom
        self.assertLess(recirc, b["recirc_cmd"])
        np.testing.assert_array_equal(damper, b["damper_cmd"])
        for return_air in (299.0, 300.0):
            old_mix = 280. + .5 * (1. + b["recirc_cmd"]) * (return_air - 280.)
            new_mix = 280. + .5 * (1. + recirc) * (return_air - 280.)
            self.assertEqual(min(285.0, old_mix), min(285.0, new_mix))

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

    def test_dispatch_runs_v53_once_and_changes_only_allocation(self):
        unit = {"run": 0, "pressure": 0, "recirc": 1, "supply": 2,
                "zones": [{"damper": 3, "valve": 5}, {"damper": 4, "valve": 6}]}
        initial = np.array([-.60, .40, -.50, -.10, .20, .30, -.10, 1., .50], dtype=np.float32)
        for same_service, label in ((True, "sat_289"), (False, "sat_289"),
                                    (True, "emergency_tail_safe")):
            with self.subTest(same_service=same_service, label=label):
                a = self.Actor(None, same_service=same_service)
                a.ctx_now = True
                a.ctx_hod = 12.0
                a.slices[id(unit)] = slice(0, 2)
                a.areas[id(unit)] = np.array([.55, .45])
                a.hvac_id = self.Equipment()
                a._cur_ahu_idx = 0
                result = tuple(np.array([.5, .4]) for _ in range(3))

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
                np.testing.assert_array_equal(continuous[[2, 5, 6, 7, 8]], initial[[2, 5, 6, 7, 8]])
                if same_service and label != "emergency_tail_safe":
                    self.assertLess(continuous[0], initial[0])
                    self.assertEqual(a.decisions["v60_same_service"], 1)
                else:
                    np.testing.assert_array_equal(continuous, initial)
                    self.assertNotIn("v60_same_service", a.decisions)
