"""Unit tests for P16 joint economic AHU dispatch, free economizer flush, honest standby, and export."""

import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np

from ..common.simulator import load_controller, validate_action
from ..p8.test_p8 import base
from ..p10.checkpoint import load_policy as p10
from ..p10.model import ZoneResponse
from .checkpoint import load_policy
from .export import export


def prime(actor, b, temperatures, steps):
    actor.baseline = b
    actor.day_steps = steps
    actor.arrived = True
    obs = np.array(temperatures, dtype=float)
    zones = b.ahus[0]["zones"]
    actor.response = ZoneResponse(obs, actor.initial_gain(b, zones))


class EconomicControllerTest(unittest.TestCase):
    def test_ablated_controller_matches_p10_and_validates_heat_command(self):
        rng = np.random.default_rng(42)
        old = p10()
        disabled = load_policy(
            econ_dispatch=False,
            smart_boiler=False,
            ahu_off_gate=False,
            pressure_trim=False,
            pre_ramp=False,
            heat_feedback=False,
            adaptive_occ=False,
            econ_flush=False,
        )
        old_meta, new_meta = base(), base()
        for step in range(240):
            obs = [int(step >= 12), 1, *rng.normal(294.5, 2.0, 2), rng.uniform(240.0, 320.0)]
            expected = old.apply(old_meta, obs, {})
            actual = disabled.apply(new_meta, obs, {})
            for key in actual:
                np.testing.assert_array_equal(actual[key], expected[key])
            if actual["discrete_action"][1]:
                self.assertEqual(actual["continuous_action"][7], 1.0)

    def test_defers_margin_only_start_and_never_skips_real_violation(self):
        a, b = load_policy(), base()
        prime(a, b, [294.07, 295.5], 13)
        act_off = a.apply(b, [1, 1, 294.07, 295.5, 270.0], {})
        self.assertEqual(act_off["discrete_action"][0], 0)
        self.assertFalse(act_off["discrete_action"].any())

        a2, b2 = load_policy(), base()
        prime(a2, b2, [293.85, 295.5], 13)
        act_on = a2.apply(b2, [1, 1, 293.85, 295.5, 270.0], {})
        self.assertEqual(act_on["discrete_action"][0], 1)
        if act_on["discrete_action"][1]:
            self.assertEqual(act_on["continuous_action"][7], 1.0)

    def test_free_economizer_eliminates_chiller_in_cool_ambient(self):
        a, b = load_policy(), base()
        prime(a, b, [297.3, 295.8], 20)
        act = a.apply(b, [1, 1, 297.3, 295.8, 287.0], {})
        sat = 295.0 + 10.0 * float(act["continuous_action"][1])
        recirc = 0.5 * (1.0 + float(act["continuous_action"][6]))
        self.assertEqual(act["discrete_action"][0], 1)
        self.assertGreaterEqual(sat, 304.5)
        self.assertLess(recirc, 0.70)
        self.assertEqual(act["discrete_action"][1], 0)

    def test_morning_free_economizer_flush_uses_zero_chiller(self):
        a, b = load_policy(), base()
        prime(a, b, [296.2, 296.0], 0)
        a.pre_steps = 7
        act = a.apply(b, [0, 1, 296.2, 296.0, 286.0], {})
        self.assertEqual(act["discrete_action"][0], 1)
        self.assertEqual(act["discrete_action"][1], 0)
        self.assertAlmostEqual(float(act["continuous_action"][1]), 1.0)   # 305 K -> chiller OFF
        self.assertAlmostEqual(float(act["continuous_action"][6]), -1.0)  # 0.0 -> 100% outside air
        self.assertAlmostEqual(float(act["continuous_action"][0]), -0.8)  # 200 Pa minimum pressure

    def test_mixed_load_does_not_heat_cooling_zone_in_hot_ambient(self):
        a, b = load_policy(), base()
        prime(a, b, [292.5, 298.2], 20)
        act = a.apply(b, [1, 1, 292.5, 298.2, 305.0], {})
        sat = 295.0 + 10.0 * float(act["continuous_action"][1])
        self.assertEqual(act["discrete_action"][0], 1)
        self.assertLess(sat, 294.0)
        if act["discrete_action"][1]:
            self.assertEqual(act["continuous_action"][7], 1.0)

    def test_smart_boiler_standby_sleeps_on_mild_night_and_holds_in_winter(self):
        a_mild, b_mild = load_policy(), base()
        prime(a_mild, b_mild, [295.5, 295.8], 0)
        act_mild = a_mild.apply(b_mild, [0, 0, 295.5, 295.8, 288.0], {})
        self.assertEqual(act_mild["discrete_action"][1], 0)
        self.assertEqual(act_mild["continuous_action"][7], -1.0)

        a_cold, b_cold = load_policy(), base()
        prime(a_cold, b_cold, [290.5, 291.0], 0)
        act_cold = a_cold.apply(b_cold, [0, 0, 290.5, 291.0, 250.0], {})
        self.assertEqual(act_cold["continuous_action"][7], 1.0)

    def test_lagged_sensor_reconciles_pending_heat_once_and_ignores_instant_boiler(self):
        a, b = load_policy(), base()
        prime(a, b, [293.0, 296.0], 13)
        a.previous_valves = np.array([0.15, 0.0])
        a.previous_tank = 340.0
        a.response.pending = (np.array([25.0, 35.0]), np.array([0.2, 0.4]))
        a.reconcile_pending_heat(b, 342.5)
        expected = 25.0 - min(0.65, a.WATER * 0.15 * 10.0)
        self.assertAlmostEqual(a.response.pending[0][0], expected)
        a.reconcile_pending_heat(b, 342.5)
        self.assertAlmostEqual(a.response.pending[0][0], expected)

        for observed in (350.0, 349.5, 309.0, np.nan):
            a2, b2 = load_policy(), base()
            prime(a2, b2, [292.0, 295.0], 14)
            a2.previous_valves = np.array([1.0, 1.0])
            a2.previous_tank = 340.0
            a2.response.pending = (np.array([25.0, 35.0]), np.array([0.2, 0.4]))
            a2.reconcile_pending_heat(b2, observed)
            np.testing.assert_array_equal(a2.response.pending[0], [25.0, 35.0])

    def test_export_reproducible_gateway_parity_and_honest_boiler(self):
        meta = dict(
            n_continuous_action=9,
            n_discrete_action=2,
            observation_field_names=[
                "comfort_mode_now",
                "comfort_mode_soon",
                "VAV_1_zone_air_temperature_sensor",
                "VAV_2_zone_air_temperature_sensor",
                "ahs_ahu_1_outside_air_temperature_sensor",
                "hws_supply_water_temperature_sensor",
                "num_occupants",
                "hod_cos_000",
                "hod_sin_000",
            ],
            temp_indices=[1],
            pressure_indices=[0, 8],
            recirculation_indices=[6],
            water_indices=[7],
            comfort_temp_window=[294, 297],
            eco_temp_window=[289, 298],
            morning_start_hour=6,
            evening_start_hour=19,
            ahu_zone_assignments={"ahu_1": ["room_2", "room_1"]},
            zone_action_indices={
                f"VAV_{i}": {
                    "supply_air_damper_percentage_command": 2 * i,
                    "reheat_valve_percentage_command": 2 * i + 1,
                }
                for i in (1, 2)
            },
        )
        spec = {"continuous_action": np.zeros(9), "discrete_action": np.zeros(2)}
        local = load_policy()
        baseline = load_controller(23)(meta, spec)
        with TemporaryDirectory() as tmp:
            out1 = Path(tmp) / "p16_a.ipynb"
            out2 = Path(tmp) / "p16_b.ipynb"
            export(out1)
            export(out2)
            self.assertEqual(out1.read_bytes(), out2.read_bytes())
            code = [c for c in json.loads(out1.read_text(encoding="utf-8"))["cells"] if c["cell_type"] == "code"]
            self.assertEqual(
                "".join(code[-1]["source"]).strip(),
                "smart_buildings_inference_server.SmartBuildingsInferenceServer(TransferPolicy).run()",
            )
            notebook = load_controller(23, path=out1)(meta, spec)

        rng = np.random.default_rng(77)
        for step in range(288):
            hod = (step / 12.0) % 24.0
            rad = 2.0 * np.pi * hod / 24.0
            mode = int(36 <= step <= 240)
            soon = int(24 <= step <= 228)
            obs = np.array(
                [
                    mode,
                    soon,
                    *rng.normal(295.0, 2.2, 2),
                    rng.uniform(250.0, 315.0),
                    rng.choice([310.0, 335.0, 350.0, np.nan]),
                    2.0,
                    np.cos(rad),
                    np.sin(rad),
                ],
                dtype=np.float32,
            )
            expected = validate_action(local.apply(baseline, obs, baseline.get_action(obs)), spec)
            deployed = validate_action(notebook.get_action(obs), spec)
            for key in expected:
                np.testing.assert_array_equal(deployed[key], expected[key])
            if deployed["discrete_action"][1]:
                self.assertEqual(deployed["continuous_action"][7], 1.0)


if __name__ == "__main__":
    unittest.main()
