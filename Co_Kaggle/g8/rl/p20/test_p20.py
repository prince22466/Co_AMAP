"""Unit tests for P20 TailSafeOptimalActor: >5 K cliff guards, ablations, honest boiler, and export."""

import json
from pathlib import Path
from tempfile import TemporaryDirectory
import time
import unittest

import numpy as np

from ..common.simulator import load_controller, validate_action
from ..p8.test_p8 import base
from ..p10.checkpoint import load_policy as load_p10
from ..p19.checkpoint import load_policy as load_p19
from .checkpoint import load_policy
from .export import export
from .model import SafeOccupancy, TailSafeZoneResponse


def prime(actor, b, temperatures, steps):
    actor.baseline = b
    actor.day_steps = steps
    actor.arrived = True
    obs = np.array(temperatures, dtype=float)
    zones = b.ahus[0]["zones"]
    actor.response = TailSafeZoneResponse(
        obs,
        actor.initial_gain(b, zones),
        adapt_memory=actor.adapt_memory,
        tail_safe=actor.tail_safe,
    )


class TailSafeOptimalActorTests(unittest.TestCase):
    def test_ablated_to_p10_and_p19_exact_parity(self):
        rng = np.random.default_rng(42)
        p10 = load_p10()
        p20_p10 = load_policy(
            tail_safe=False,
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
            expected = p10.apply(bm0, obs, {})
            actual = p20_p10.apply(bm1, obs, {})
            for key in actual:
                np.testing.assert_array_equal(actual[key], expected[key])

        rng2 = np.random.default_rng(1919)
        p19 = load_p19()
        p20_p19 = load_policy(tail_safe=False)
        b19, b20 = base(), base()
        for step in range(200):
            obs = [int(step >= 12), 1, *rng2.normal(294.5, 1.8, 2), rng2.uniform(245.0, 315.0)]
            expected = p19.apply(b19, obs, {})
            actual = p20_p19.apply(b20, obs, {})
            for key in actual:
                np.testing.assert_array_equal(actual[key], expected[key])

    def test_emergency_cooling_escalates_and_heating_avoids_coil_saturation(self):
        # 1. Severe overheating (>1.5 K): cooling airflow escalates above P10's 512 Pa (1.60) cap!
        actor_c, bc = load_policy(), base()
        prime(actor_c, bc, [303.0, 295.0], 24)
        actor_c.response.gain[0] = 0.15
        act_c = actor_c.apply(bc, [1, 1, 303.0, 295.0, 315.0], {})
        self.assertEqual(act_c["discrete_action"][0], 1)
        self.assertGreater(float(act_c["continuous_action"][0]), -0.488)
        self.assertIn("emergency_tail_safe", actor_c.decisions)

        # 2. Severe Arctic cold (<292 K): heating MUST cap airflow at coil optimum (<= 1.60) so cold
        #    supply air never overwhelms the saturated VAV water reheat coil!
        actor_h, bh = load_policy(), base()
        prime(actor_h, bh, [288.0, 295.0], 24)
        actor_h.response.gain[0] = 0.15
        act_h = actor_h.apply(bh, [1, 1, 288.0, 295.0, 245.0], {})
        self.assertEqual(act_h["discrete_action"][0], 1)
        self.assertEqual(act_h["discrete_action"][1], 1)
        self.assertEqual(act_h["continuous_action"][7], 1.0)
        self.assertLessEqual(float(act_h["continuous_action"][0]), -0.487)
        self.assertIn("emergency_tail_safe", actor_h.decisions)

    def test_emergency_mixed_load_cools_overheating_zone_instead_of_305k_hot_blast(self):
        actor, b = load_policy(), base()
        # Hot day (310 K): Zone 0 is cold (291.5 K), Zone 1 is overheating (300.0 K)
        prime(actor, b, [291.5, 300.0], 24)
        act = actor.apply(b, [1, 1, 291.5, 300.0, 310.0], {})
        sat_k = 295.0 + 10.0 * float(act["continuous_action"][1])
        self.assertEqual(act["discrete_action"][0], 1)
        self.assertLessEqual(sat_k, 289.5)  # Forces cooling SAT, never 305 K hot blast!
        if act["discrete_action"][1]:
            self.assertEqual(act["continuous_action"][7], 1.0)

    def test_safe_occupancy_respects_headcount_conservation(self):
        occ = SafeOccupancy(size=4, room_cap=1, headcount_guard=True)
        occ.counts[:] = 1  # Suppose noisy pulses marked all 4 rooms vacant
        occ.confidence_err[:] = np.array([0.005, 0.015, 0.002, 0.018])
        occ.people = 2.0
        # With 2 people still present and room_cap=1, at most 2 rooms may be vacant!
        vacant = occ.update(2.0, np.zeros(4), np.ones(4, dtype=bool), room_cap=1)
        self.assertEqual(int(vacant.sum()), 2)
        # Must keep the two highest-confidence (lowest error) rooms: indices 0 and 2
        self.assertTrue(vacant[0] and vacant[2])
        self.assertFalse(vacant[1] or vacant[3])

    def test_empty_workday_uses_bounded_standby_and_enforces_floor(self):
        actor, b = load_policy(), base()
        b.fields["num_occupants"] = 5
        prime(actor, b, [288.8, 295.0], 10)
        actor.arrived = False
        # Zone 0 breached 294 - 4.5 = 289.5 K on an empty workday -> must turn AHU ON to enforce floor!
        act = actor.apply(b, [1, 1, 288.8, 295.0, 250.0, 0.0], {})
        self.assertTrue(actor.ctx_empty)
        self.assertEqual(act["discrete_action"][0], 1)
        self.assertEqual(act["discrete_action"][1], 1)
        self.assertEqual(act["continuous_action"][7], 1.0)

    def test_overnight_setback_clamps_for_low_gain_zone(self):
        actor, b = load_policy(), base()
        prime(actor, b, [294.0, 294.0], 0)
        actor.response.gain = np.array([0.07, 0.90])  # Zone 0 is huge/slow, Zone 1 is small/fast
        actor.ctx_outdoor = [245.0]
        low, high = actor._night_setback_band(b, 294.0, 297.0)
        # Slow zone must be protected with a shallower overnight drop than -18 K while fast zone stays at -18 K
        self.assertGreater(low[0], 294.0 - 18.0)
        self.assertGreater(low[0], low[1])

    def test_honest_boiler_invariant_and_speed(self):
        rng = np.random.default_rng(20)
        actor, b = load_policy(), base()
        for step in range(300):
            now = int(20 <= step <= 260)
            soon = int(8 <= step <= 248)
            obs = [now, soon, *rng.normal(294.0, 2.2, 2), rng.uniform(245.0, 315.0)]
            action = actor.apply(b, obs, {})
            self.assertEqual(action["continuous_action"].dtype, np.float32)
            self.assertEqual(action["discrete_action"].dtype, np.int32)
            self.assertTrue(np.all(np.abs(action["continuous_action"]) <= 1.0))
            if action["discrete_action"][b.water_run]:
                self.assertEqual(action["continuous_action"][b.water_supply], 1.0)

        actor2, b2 = load_policy(horizon=10), base()
        prime(actor2, b2, [296.95, 295.2], 24)
        obs = [1, 1, 296.95, 295.2, 305.0]
        for _ in range(5):
            actor2.apply(b2, obs, {})
        t0 = time.process_time()
        n = 100
        for _ in range(n):
            actor2.apply(b2, obs, {})
        self.assertLess((time.process_time() - t0) * 1000.0 / n, 3.0)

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
            out1 = Path(tmp) / "p20_a.ipynb"
            out2 = Path(tmp) / "p20_b.ipynb"
            export(out1)
            export(out2)
            self.assertEqual(out1.read_bytes(), out2.read_bytes())
            code = [c for c in json.loads(out1.read_text(encoding="utf-8"))["cells"] if c["cell_type"] == "code"]
            self.assertEqual(
                "".join(code[-1]["source"]).strip(),
                "smart_buildings_inference_server.SmartBuildingsInferenceServer(TransferPolicy).run()",
            )
            notebook = load_controller(23, path=out1)(meta, spec)

        rng = np.random.default_rng(2020)
        for step in range(288):
            hod = (step / 12.0) % 24.0
            rad = 2.0 * np.pi * hod / 24.0
            dow_rad = 2.0 * np.pi * (1.0 / 7.0)
            now = int(6.0 <= hod < 19.0)
            soon = int(5.0 <= hod < 18.0)
            obs = np.array([
                now, soon,
                *rng.normal(295.0, 2.2, 2),
                rng.uniform(245.0, 315.0),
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
