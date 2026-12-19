"""Unit tests for P19 UnifiedOptimalActor: ablation parity, physics, honest boiler, speed, and export."""

import json
from pathlib import Path
from tempfile import TemporaryDirectory
import time
import unittest

import numpy as np

from ..common.simulator import load_controller, validate_action
from ..p8.test_p8 import base
from ..p10.checkpoint import load_policy as load_p10
from .checkpoint import load_policy
from .export import export
from .model import UnifiedZoneResponse


def prime(actor, b, temperatures, steps):
    actor.baseline = b
    actor.day_steps = steps
    actor.arrived = True
    obs = np.array(temperatures, dtype=float)
    zones = b.ahus[0]["zones"]
    actor.response = UnifiedZoneResponse(obs, actor.initial_gain(b, zones), adapt_memory=actor.adapt_memory)


class UnifiedOptimalActorTests(unittest.TestCase):
    def test_ablated_controller_matches_p10_exactly(self):
        rng = np.random.default_rng(42)
        old = load_p10()
        disabled = load_policy(
            adapt_memory=False,
            adaptive_recovery=False,
            econ_flush=False,
            mpc_enabled=False,
            smart_boiler=False,
            adaptive_occ=False,
            heat_feedback=False,
        )
        bm0, bm1 = base(), base()
        for step in range(200):
            obs = [int(step >= 12), 1, *rng.normal(294.5, 2.0, 2), rng.uniform(245.0, 315.0)]
            expected = old.apply(bm0, obs, {})
            actual = disabled.apply(bm1, obs, {})
            for key in actual:
                np.testing.assert_array_equal(actual[key], expected[key])

    def test_honest_boiler_invariant_and_bounds(self):
        rng = np.random.default_rng(19)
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

    def test_coasts_off_inside_band_and_protects_real_violation(self):
        actor, b = load_policy(), base()
        prime(actor, b, [294.07, 295.4], 24)
        act_off = actor.apply(b, [1, 1, 294.07, 295.4, 255.0], {})
        self.assertEqual(act_off["discrete_action"][0], 0)
        self.assertEqual(act_off["discrete_action"][1], 0)

        for temps, outside in (([293.6, 295.0], 255.0), ([297.4, 295.5], 310.0)):
            actor2, b2 = load_policy(), base()
            prime(actor2, b2, temps, 24)
            act_on = actor2.apply(b2, [1, 1, *temps, outside], {})
            self.assertEqual(act_on["discrete_action"][0], 1)

    def test_morning_free_economizer_flush(self):
        a, b = load_policy(), base()
        prime(a, b, [296.2, 296.0], 0)
        a.pre_steps = 7
        act = a.apply(b, [0, 1, 296.2, 296.0, 286.0], {})
        self.assertEqual(act["discrete_action"][0], 1)
        self.assertEqual(act["discrete_action"][1], 0)
        self.assertAlmostEqual(float(act["continuous_action"][1]), 1.0)   # 305 K -> chiller OFF
        self.assertAlmostEqual(float(act["continuous_action"][6]), -1.0)  # 0.0 -> 100% outside air
        self.assertAlmostEqual(float(act["continuous_action"][0]), -0.8)  # 200 Pa minimum pressure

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

    def test_export_reproducible_and_gateway_exact_action_parity(self):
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
            out1 = Path(tmp) / "p19_a.ipynb"
            out2 = Path(tmp) / "p19_b.ipynb"
            export(out1)
            export(out2)
            self.assertEqual(out1.read_bytes(), out2.read_bytes())
            code = [c for c in json.loads(out1.read_text(encoding="utf-8"))["cells"] if c["cell_type"] == "code"]
            self.assertEqual(
                "".join(code[-1]["source"]).strip(),
                "smart_buildings_inference_server.SmartBuildingsInferenceServer(TransferPolicy).run()",
            )
            notebook = load_controller(23, path=out1)(meta, spec)

        rng = np.random.default_rng(1919)
        for step in range(288):
            hod = (step / 12.0) % 24.0
            rad = 2.0 * np.pi * hod / 24.0
            dow_rad = 2.0 * np.pi * (1.0 / 7.0)
            now = int(6.0 <= hod < 19.0)
            soon = int(5.0 <= hod < 18.0)
            obs = np.array([
                now, soon,
                *rng.normal(295.0, 1.8, 2),
                rng.uniform(248.0, 315.0),
                rng.choice([310.0, 339.5, 350.0, np.nan]),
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
