"""Unit tests for P17 AdaptiveThermalActor: dynamics, recovery, departures, boiler, and export."""

import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np

from ..common.simulator import load_controller, validate_action
from ..p8.test_p8 import base
from ..p10.checkpoint import load_policy as p10
from .checkpoint import load_policy
from .export import export
from .model import AdaptiveZoneResponse


def prime(actor, b, temperatures, steps):
    actor.baseline = b
    actor.day_steps = steps
    actor.arrived = True
    obs = np.array(temperatures, dtype=float)
    zones = b.ahus[0]["zones"]
    actor.response = AdaptiveZoneResponse(obs, actor.initial_gain(b, zones), adapt_memory=actor.adapt_memory)


class AdaptiveThermalActorTests(unittest.TestCase):
    def test_ablated_controller_matches_p10_exactly(self):
        rng = np.random.default_rng(42)
        old = p10()
        disabled = load_policy(
            adapt_memory=False,
            adaptive_margin=False,
            adaptive_recovery=False,
            eod_coast=False,
            adaptive_departures=False,
            honest_standby=False,
            heat_feedback=False,
            econ_free=False,
            buffer_steps=0.0,
        )
        bm0, bm1 = base(), base()
        for step in range(240):
            obs = [int(step >= 12), 1, *rng.normal(294.5, 2.0, 2), rng.uniform(240.0, 320.0)]
            expected = old.apply(bm0, obs, {})
            actual = disabled.apply(bm1, obs, {})
            for key in actual:
                np.testing.assert_array_equal(actual[key], expected[key])

    def test_inferred_room_cap_handles_1_2_and_3_occupant_buildings(self):
        actor = load_policy()
        actor.peak_people = 18.0
        self.assertEqual(actor.inferred_room_cap(20), 1)
        actor.peak_people = 36.0
        self.assertEqual(actor.inferred_room_cap(20), 2)
        actor.peak_people = 54.0
        self.assertEqual(actor.inferred_room_cap(20), 3)

    def test_eod_1855_shutoff_and_honest_boiler(self):
        a, b = load_policy(), base()
        prime(a, b, [293.5, 294.0], 140)
        a.saw_soon_today = True
        a.end_steps = 11  # Next occupied step with soon=0 -> end_steps becomes 12 (18:55)
        act = a.apply(b, [1, 0, 293.5, 294.0, 255.0], {})
        self.assertEqual(act["discrete_action"][0], 0)
        self.assertEqual(act["discrete_action"][1], 0)

    def test_adaptive_recovery_defers_mild_morning_and_starts_freezing_morning_early(self):
        # Mild morning: rooms at 294.5 K, 5 steps left -> stays OFF
        a_mild, b_mild = load_policy(), base()
        prime(a_mild, b_mild, [294.5, 295.0], 0)
        a_mild.pre_steps = 7
        act_mild = a_mild.apply(b_mild, [0, 1, 294.5, 295.0, 285.0], {})
        self.assertEqual(act_mild["discrete_action"][0], 0)

        # Freezing morning: rooms at 283 K in Fairbanks, 5 steps left (earlier than P10's 4) -> starts early!
        a_cold, b_cold = load_policy(), base()
        prime(a_cold, b_cold, [283.0, 284.0], 0)
        a_cold.pre_steps = 7
        act_cold = a_cold.apply(b_cold, [0, 1, 283.0, 284.0, 245.0], {})
        self.assertEqual(act_cold["discrete_action"][0], 1)
        if act_cold["discrete_action"][1]:
            self.assertEqual(act_cold["continuous_action"][7], 1.0)

    def test_export_reproducible_and_gateway_exact_action_parity(self):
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
            out1 = Path(tmp) / "p17_a.ipynb"
            out2 = Path(tmp) / "p17_b.ipynb"
            export(out1)
            export(out2)
            self.assertEqual(out1.read_bytes(), out2.read_bytes())
            code = [c for c in json.loads(out1.read_text(encoding="utf-8"))["cells"] if c["cell_type"] == "code"]
            self.assertEqual(
                "".join(code[-1]["source"]).strip(),
                "smart_buildings_inference_server.SmartBuildingsInferenceServer(TransferPolicy).run()",
            )
            notebook = load_controller(23, path=out1)(meta, spec)

        rng = np.random.default_rng(1717)
        for step in range(288):
            now = int(36 <= step <= 240)
            soon = int(24 <= step <= 228)
            obs = np.array(
                [
                    now,
                    soon,
                    *rng.normal(294.5, 1.8, 2),
                    rng.uniform(245.0, 312.0),
                    rng.choice([310.0, 340.0, 350.0, np.nan]),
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
