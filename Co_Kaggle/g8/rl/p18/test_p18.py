"""Unit tests for P18 vectorized multi-mode receding-horizon MPC controller."""

import json
from pathlib import Path
from tempfile import TemporaryDirectory
import time
import unittest

import numpy as np

from ..common.simulator import load_controller, validate_action
from ..p8.test_p8 import base
from ..p10.checkpoint import load_policy as load_p10
from ..p10.model import ZoneResponse
from .checkpoint import load_policy
from .export import export
from .model import MpcActor


def prime(actor, b, temperatures, steps):
    actor.baseline = b
    actor.day_steps = steps
    actor.arrived = True
    obs = np.array(temperatures, dtype=float)
    zones = b.ahus[0]["zones"]
    actor.response = ZoneResponse(obs, actor.initial_gain(b, zones))
    actor.sigma = np.full(len(zones), 0.025, dtype=float)
    actor.last_predicted = obs.copy()


class MpcControllerTests(unittest.TestCase):
    def test_exact_recurrence_and_ablated_matches_p10(self):
        rng = np.random.default_rng(42)
        old = load_p10()
        disabled = load_policy(
            mpc_enabled=False, standby_enabled=False, heat_feedback=False, adaptive_occ=False
        )
        bm0, bm1 = base(), base()
        for step in range(200):
            obs = [int(step >= 12), 1, *rng.normal(294.5, 2.0, 2), rng.uniform(245.0, 315.0)]
            expected = old.apply(bm0, obs, {})
            actual = disabled.apply(bm1, obs, {})
            for key in actual:
                np.testing.assert_array_equal(actual[key], expected[key])

    def test_honest_boiler_setpoint_always_350k_when_heating(self):
        rng = np.random.default_rng(7)
        actor, b = load_policy(), base()
        for step in range(300):
            now = int(20 <= step <= 260)
            soon = int(8 <= step <= 248)
            obs = [now, soon, *rng.normal(294.0, 1.8, 2), rng.uniform(245.0, 315.0)]
            action = actor.apply(b, obs, {})
            self.assertEqual(action["continuous_action"].dtype, np.float32)
            self.assertEqual(action["discrete_action"].dtype, np.int32)
            self.assertTrue(np.all(np.abs(action["continuous_action"]) <= 1.0))
            if action["discrete_action"][b.water_run]:
                self.assertEqual(action["continuous_action"][b.water_supply], 1.0)

    def test_coasts_off_when_safely_inside_comfort_band(self):
        temps = [294.07, 295.4]
        actor, b = load_policy(), base()
        prime(actor, b, temps, 24)
        obs = [1, 1, *temps, 255.0]
        action = actor.apply(b, obs, {})
        self.assertEqual(action["discrete_action"][0], 0)
        self.assertEqual(action["discrete_action"][1], 0)

    def test_vacant_room_drift_does_not_trigger_extreme_fallback_or_reheat(self):
        actor, b = load_policy(), base()
        prime(actor, b, [294.07, 291.5], 100)
        actor.last_occ_now = True
        actor.last_occ_soon = True
        low = np.array([294.1, 290.0])  # Zone 1 is vacant (low = 294 - 4 = 290 K)
        high = np.array([296.9, 301.0])
        current = np.array([294.07, 291.5])
        idle = np.array([294.06, 291.4])
        gain = actor.response.gain
        lower = (low - idle) / gain
        upper = (high - idle) / gain
        demand = np.clip(0.0, lower, upper)
        c, d = b._make_idle_actions()
        actor.dispatch(b.ahus[0], 255.0, current, demand, lower, low, high, c, d)
        self.assertNotIn("fallback_extreme", actor.decisions)

    def test_does_not_skip_real_violation(self):
        for temps, outside in (([293.6, 295.0], 255.0), ([297.4, 295.5], 310.0)):
            actor, b = load_policy(), base()
            prime(actor, b, temps, 24)
            action = actor.apply(b, [1, 1, *temps, outside], {})
            self.assertEqual(action["discrete_action"][0], 1)

    def test_time_decoding_and_tou_weights(self):
        b = base()
        b.fields.update({"hod_cos_000": 5, "hod_sin_000": 6, "dow_cos_000": 7, "dow_sin_000": 8})
        hod_rad = 2.0 * np.pi * (15.0 / 24.0)
        dow_rad = 2.0 * np.pi * (2.0 / 7.0)
        obs = [1, 1, 295.0, 295.0, 305.0, np.cos(hod_rad), np.sin(hod_rad), np.cos(dow_rad), np.sin(dow_rad)]
        hod, weekday = MpcActor._decode_time(b, obs)
        self.assertAlmostEqual(hod, 15.0, places=5)
        self.assertTrue(weekday)
        actor = load_policy()
        actor.baseline = b
        actor.last_hod = 11.5
        actor.last_weekday = True
        w_e, w_g, occ, t_e, t_g, t_s = actor._step_weights(10, True, True)
        self.assertGreater(w_e[8], w_e[0])
        self.assertGreater(t_e, w_e[0])
        self.assertTrue(np.all(occ))
        self.assertEqual(t_s, 1.0)

    def test_vectorized_speed_under_3ms_per_step(self):
        actor, b = load_policy(horizon=10), base()
        prime(actor, b, [296.95, 295.2], 24)
        obs = [1, 1, 296.95, 295.2, 305.0]
        for _ in range(5):
            actor.apply(b, obs, {})
        t0 = time.process_time()
        n = 100
        for _ in range(n):
            actor.apply(b, obs, {})
        ms_per_step = (time.process_time() - t0) * 1000.0 / n
        self.assertLess(ms_per_step, 3.0)

    def test_export_and_gateway_exact_action_parity(self):
        meta = dict(
            n_continuous_action=9, n_discrete_action=2,
            observation_field_names=[
                "comfort_mode_now", "comfort_mode_soon",
                "VAV_1_zone_air_temperature_sensor", "VAV_2_zone_air_temperature_sensor",
                "ahs_ahu_1_outside_air_temperature_sensor",
                "hws_supply_water_temperature_sensor", "num_occupants",
                "hod_cos_000", "hod_sin_000", "dow_cos_000", "dow_sin_000",
            ],
            temp_indices=[1], pressure_indices=[0, 8], recirculation_indices=[6], water_indices=[7],
            comfort_temp_window=[294, 297], eco_temp_window=[289, 298],
            morning_start_hour=6, evening_start_hour=19,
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
            out1 = Path(tmp) / "p18_a.ipynb"
            out2 = Path(tmp) / "p18_b.ipynb"
            export(out1)
            export(out2)
            self.assertEqual(out1.read_bytes(), out2.read_bytes())
            code = [c for c in json.loads(out1.read_text(encoding="utf-8"))["cells"] if c["cell_type"] == "code"]
            self.assertEqual(
                "".join(code[-1]["source"]).strip(),
                "smart_buildings_inference_server.SmartBuildingsInferenceServer(TransferPolicy).run()",
            )
            notebook = load_controller(23, path=out1)(meta, spec)

        rng = np.random.default_rng(123)
        for step in range(288):
            hod = (step / 12.0) % 24.0
            rad = 2.0 * np.pi * hod / 24.0
            dow_rad = 2.0 * np.pi * (1.0 / 7.0)
            now = int(6.0 <= hod < 19.0)
            soon = int(5.0 <= hod < 18.0)
            obs = np.array([
                now, soon,
                *rng.normal(295.0, 1.8, 2),
                rng.uniform(250.0, 315.0),
                rng.choice([335.0, 345.0, 350.0, np.nan]),
                4.0 if now else 0.0,
                np.cos(rad), np.sin(rad), np.cos(dow_rad), np.sin(dow_rad),
            ], dtype=np.float32)
            expected = validate_action(local.apply(baseline, obs, baseline.get_action(obs)), spec)
            deployed = validate_action(notebook.get_action(obs), spec)
            for key in expected:
                np.testing.assert_array_equal(deployed[key], expected[key])
            if deployed["discrete_action"][1]:
                self.assertEqual(deployed["continuous_action"][7], 1.0)


if __name__ == "__main__":
    unittest.main()
