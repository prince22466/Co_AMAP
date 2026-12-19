"""Unit tests for P15 BatchDutyActor: physics, honest boiler, ablation parity, and export."""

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
    actor.prev_pred = obs.copy()


class BatchDutyActorTests(unittest.TestCase):
    def test_ablated_controller_matches_p10_exactly(self):
        rng = np.random.default_rng(42)
        old = p10()
        disabled = load_policy(
            batch_heat=False,
            coast_gate=False,
            smart_boiler=False,
            econ_free=False,
            adaptive_occ=False,
            heat_feedback=False,
        )
        bm0, bm1 = base(), base()
        for step in range(240):
            obs = [int(step >= 12), 1, *rng.normal(294.5, 2.0, 2), rng.uniform(240.0, 320.0)]
            expected = old.apply(bm0, obs, {})
            actual = disabled.apply(bm1, obs, {})
            for key in actual:
                np.testing.assert_array_equal(actual[key], expected[key])

    def test_coasts_off_inside_band_and_never_skips_real_violation(self):
        a, b = load_policy(), base()
        prime(a, b, [294.06, 295.5], 15)
        act_off = a.apply(b, [1, 1, 294.06, 295.5, 255.0], {})
        self.assertEqual(act_off["discrete_action"][0], 0)
        self.assertEqual(act_off["discrete_action"][1], 0)

        a2, b2 = load_policy(), base()
        prime(a2, b2, [293.7, 295.5], 15)
        act_on = a2.apply(b2, [1, 1, 293.7, 295.5, 255.0], {})
        self.assertEqual(act_on["discrete_action"][0], 1)
        if act_on["discrete_action"][1]:
            self.assertEqual(act_on["continuous_action"][7], 1.0)

    def test_synchronized_batch_heating_uses_honest_350k_and_caps_fan_pressure(self):
        a, b = load_policy(), base()
        prime(a, b, [293.85, 294.2], 24)
        # Simulate slight cooling drift so batch heating triggers at peak=1.0
        a.response.last = np.array([294.05, 294.35])
        a.response.last_delta = np.array([-0.15, -0.10])
        act = a.apply(b, [1, 1, 293.85, 294.2, 250.0], {})
        self.assertEqual(act["discrete_action"][0], 1)
        self.assertEqual(act["discrete_action"][1], 1)
        self.assertEqual(act["continuous_action"][7], 1.0)
        # Fan pressure stays at minimum 200 Pa (action == -0.8) when base load fits peak=1.0
        self.assertLessEqual(act["continuous_action"][0], -0.79)

    def test_online_instantaneous_vs_lagged_boiler_detection(self):
        a_inst, b_inst = load_policy(), base()
        b_inst.fields["hws_supply_water_temperature_sensor"] = 5
        prime(a_inst, b_inst, [295.5, 295.8], 0)
        # Step 1: mild night -> commands 310 K while tank is 340 K
        act1 = a_inst.apply(b_inst, [0, 0, 295.5, 295.8, 288.0, 340.0], {})
        self.assertEqual(act1["continuous_action"][7], -1.0)
        # Step 2: instantaneous tank jumps immediately to 310 K -> detected!
        a_inst.apply(b_inst, [0, 0, 295.5, 295.8, 250.0, 310.0], {})
        self.assertTrue(a_inst.instant_boiler)

        a_lag, b_lag = load_policy(), base()
        b_lag.fields["hws_supply_water_temperature_sensor"] = 5
        prime(a_lag, b_lag, [295.5, 295.8], 0)
        a_lag.apply(b_lag, [0, 0, 295.5, 295.8, 288.0, 340.0], {})
        # Lagged tank drops only 0.5 K -> detected as lagged!
        a_lag.apply(b_lag, [0, 0, 295.5, 295.8, 288.0, 339.5], {})
        self.assertFalse(a_lag.instant_boiler)

    def test_export_and_gateway_exact_action_parity(self):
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
            out1 = Path(tmp) / "p15_a.ipynb"
            out2 = Path(tmp) / "p15_b.ipynb"
            export(out1)
            export(out2)
            self.assertEqual(out1.read_bytes(), out2.read_bytes())
            code = [c for c in json.loads(out1.read_text(encoding="utf-8"))["cells"] if c["cell_type"] == "code"]
            self.assertEqual(
                "".join(code[-1]["source"]).strip(),
                "smart_buildings_inference_server.SmartBuildingsInferenceServer(TransferPolicy).run()",
            )
            notebook = load_controller(23, path=out1)(meta, spec)

        rng = np.random.default_rng(1515)
        for step in range(288):
            now = int(36 <= step <= 240)
            soon = int(24 <= step <= 228)
            obs = np.array(
                [
                    now,
                    soon,
                    *rng.normal(294.5, 1.8, 2),
                    rng.uniform(245.0, 312.0),
                    rng.choice([310.0, 339.5, 350.0, np.nan]),
                    2.0 if now else 0.0,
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
