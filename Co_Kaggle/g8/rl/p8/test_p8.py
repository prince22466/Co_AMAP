"""Policy invariants, fallback and strict benchmark-gate regressions."""
import copy
from dataclasses import replace
import json
import math
import unittest
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np

from .checkpoint import BEST, load_candidate
from .evaluate import REFERENCE, report, verify_reference
from .model import LoadActor, Settings


def base():
    zones = [{"temp": 2, "damper": 2, "valve": 3},
             {"temp": 3, "damper": 4, "valve": 5}]
    return SimpleNamespace(
        fields={"comfort_mode_now": 0, "comfort_mode_soon": 1},
        comfort=(294., 297.),
        ahus=[{"zones": zones, "pressure": 0, "supply": 1,
               "run": 0, "outdoor": 4, "recirc": 6}],
        water_run=1, water_supply=7, water_pressure=8,
        _make_idle_actions=lambda: (np.full(9, -1., dtype=np.float32),
                                   np.zeros(2, dtype=np.int32)),
        _value=lambda obs, idx: float(obs[idx]) if idx is not None else math.nan,
        _outdoor_temperature=lambda obs, idx: 295 + 10 * obs[idx],
        _read_zone=lambda obs, z, band: (
            {"temperature_k": obs[z["temp"]],
             "heating_error_k": max(0., band[0] - obs[z["temp"]])}
            if math.isfinite(obs[z["temp"]]) else None),
    )


class P8Tests(unittest.TestCase):
    def test_severe_heat_escalates_and_boiler_resets(self):
        a = LoadActor(Mock())
        b = base()
        mild = a.apply(b, [1, 0, 294, 295, 255], {})
        severe = a.apply(b, [1, 0, 287, 280, 255], {})
        self.assertGreater(severe["continuous_action"][0], mild["continuous_action"][0])
        self.assertGreater(severe["continuous_action"][7], mild["continuous_action"][7])
        self.assertGreater(severe["continuous_action"][8], mild["continuous_action"][8])
        self.assertEqual(severe["continuous_action"][1], 1.)
        for action in (mild, severe):
            self.assertEqual(action["continuous_action"].dtype, np.float32)
            self.assertEqual(action["discrete_action"].dtype, np.int32)
            self.assertTrue(np.all(np.abs(action["continuous_action"]) <= 1.))
            np.testing.assert_array_equal(action["discrete_action"], [1, 1])

    def test_warm_capacity_escalation(self):
        a, b = LoadActor(Mock(), Settings(warm_escalation_only=False)), base()
        moderate = a.apply(b, [1, 0, 295, 298, 310], {})
        severe = a.apply(b, [1, 0, 301, 309, 310], {})
        self.assertGreater(severe["continuous_action"][0], moderate["continuous_action"][0])
        self.assertEqual(severe["discrete_action"][1], 0)
        self.assertEqual(severe["continuous_action"][3], -1.)
        self.assertEqual(severe["continuous_action"][5], -1.)

    def test_parent_fallback_and_ablations(self):
        parent = Mock()
        a, b = LoadActor(parent), base()
        for obs in ([1, 0, 295, float("nan"), 255],
                    [1, 0, 295, 295, float("nan")],
                    [1, 0, 295, 295, 285],
                    [1, 0, 290, 300, 310]):
            self.assertIs(a.apply(b, obs, {}), parent.apply.return_value)
        disabled = replace(a, cold_enabled=False, warm_enabled=False)
        self.assertIs(disabled.apply(b, [1, 0, 280, 290, 250], {}), parent.apply.return_value)

    def test_idle_and_standardized_weather(self):
        a, b = LoadActor(Mock()), base()
        idle = a.apply(b, [0, 0, 292, 295, 260], {})
        self.assertFalse(idle["discrete_action"].any())
        x = a.apply(b, [1, 0, 290, 300, 265], {})
        y = a.apply(b, [1, 0, 290, 300, -3], {})
        for k in x:
            np.testing.assert_array_equal(x[k], y[k])

    def test_settings_validation_and_checkpoint(self):
        with self.assertRaises(ValueError):
            Settings(heating_cap=float("nan"))
        self.assertIsInstance(load_candidate(BEST), LoadActor)

    def test_gate_only_accepts_complete_same_panel(self):
        ref = json.loads(REFERENCE.read_text(encoding="utf-8"))
        rows = copy.deepcopy(verify_reference(ref))
        self.assertFalse(report(ref, rows, "test")["meets_30_percent"])
        for r in rows:
            r["mean_loss"] *= .69
            r["loss_components"] = {k: v * .69 for k, v in r["loss_components"].items()}
        self.assertTrue(report(ref, rows, "test")["meets_30_percent"])
        with self.assertRaises(ValueError):
            report(ref, rows[:-1], "test")
        with self.assertRaises(ValueError):
            report(ref, rows[::-1], "test")
        rows[0]["steps"] = 8640
        with self.assertRaises(ValueError):
            report(ref, rows, "test")
