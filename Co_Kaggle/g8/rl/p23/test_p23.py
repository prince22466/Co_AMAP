"""Unit tests for P23 AdaptiveBuildingActor: material ID, HVAC ID, P21/P19/P10 parity, honest boiler, export."""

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
from ..p21.checkpoint import load_policy as load_p21
from .checkpoint import load_policy
from .export import export
from .model import AdaptiveMaterialZoneResponse, AdaptiveSafeOccupancy, HvacSystemId


def prime(actor, b, temperatures, steps):
    actor.baseline = b
    actor.day_steps = steps
    actor.arrived = True
    obs = np.array(temperatures, dtype=float)
    zones = b.ahus[0]["zones"]
    actor.response = AdaptiveMaterialZoneResponse(
        obs,
        actor.initial_gain(b, zones),
        adapt_memory=actor.adapt_memory,
        tail_safe=actor.tail_safe,
        adaptive_materials=actor.adaptive_materials,
    )


class AdaptiveBuildingActorTests(unittest.TestCase):
    def test_ablated_to_p21_p19_and_p10_exact_parity(self):
        rng0 = np.random.default_rng(42)
        p10 = load_p10()
        p23_p10 = load_policy(
            tail_safe=False,
            adaptive_materials=False,
            adaptive_hvac=False,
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
            obs = [int(step >= 12), 1, *rng0.normal(294.5, 2.0, 2), rng0.uniform(245.0, 315.0)]
            for key in ("continuous_action", "discrete_action"):
                np.testing.assert_array_equal(p23_p10.apply(bm1, obs, {})[key], p10.apply(bm0, obs, {})[key])

        rng1 = np.random.default_rng(1919)
        p19 = load_p19()
        p23_p19 = load_policy(tail_safe=False, adaptive_materials=False, adaptive_hvac=False)
        b19, b23 = base(), base()
        for step in range(200):
            obs = [int(step >= 12), 1, *rng1.normal(294.5, 1.8, 2), rng1.uniform(245.0, 315.0)]
            for key in ("continuous_action", "discrete_action"):
                np.testing.assert_array_equal(p23_p19.apply(b23, obs, {})[key], p19.apply(b19, obs, {})[key])

        rng2 = np.random.default_rng(2121)
        p21 = load_p21()
        p23_p21 = load_policy(adaptive_materials=False, adaptive_hvac=False)
        b21, b23b = base(), base()
        for step in range(200):
            obs = [int(step >= 12), 1, *rng2.normal(294.5, 1.8, 2), rng2.uniform(245.0, 315.0)]
            for key in ("continuous_action", "discrete_action"):
                np.testing.assert_array_equal(p23_p21.apply(b23b, obs, {})[key], p21.apply(b21, obs, {})[key])

    def test_online_material_ua_and_slab_adaptation(self):
        r = AdaptiveMaterialZoneResponse(
            np.array([294.0, 294.0]), np.array([0.4, 0.4]), adaptive_materials=True
        )
        # Simulate a leaky building in Arctic cold (-28 C / 245 K): temperature drops steadily with zero HVAC power.
        temp = np.array([294.0, 294.0])
        out = np.array([245.0, 245.0])
        for _ in range(40):
            temp = temp - 0.12  # strong cold drift
            r.predict(temp, outdoor=out)
        # Both ua_env and latent slab gap should have adapted meaningfully in the physical direction.
        self.assertGreater(float(r.ua_env.min()), r.UA_INIT)
        self.assertGreater(float(r.slab_temp.min()), float(temp.min()))

    def test_hvac_system_id_detects_ashp_flow_cap_and_tank_rates(self):
        hid = HvacSystemId(
            metadata={"heat_source": "air_source_heat_pump", "min_damper_setting": 0.15, "max_recirculation": 0.65},
            field_names=["ahs_ahu_1_supply_air_flowrate_sensor"],
            num_ahus=2,
        )
        self.assertTrue(hid.is_ashp)
        self.assertAlmostEqual(hid.min_damper, 0.15)
        self.assertAlmostEqual(hid.max_recirc, 0.65)
        self.assertLess(hid.ashp_cop(250.0), hid.ashp_cop(290.0))

        # Online tank heating rate adaptation from 0.5 -> faster 1.2 K/step boiler
        for k in range(15):
            hid.update_tank_rates(320.0, 321.2, 350.0, instant_boiler=False)
        self.assertGreater(hid.boiler_heat_rate, 1.0)
        self.assertAlmostEqual(hid.estimate_next_tank(330.0, False), 330.0 + hid.boiler_heat_rate, places=4)

        # Online AHU flow ceiling saturation detection (real ceiling = 11.5 m3/s < default 18.5)
        for _ in range(10):
            hid.update_ahu_flow_cap(0, 11.5, 16.0)
        self.assertLess(hid.get_ahu_max_flow(0), 13.0)
        self.assertAlmostEqual(hid.get_ahu_max_flow(1), HvacSystemId.DEFAULT_MAX_FLOW_M3_S)

    def test_safe_occupancy_headcount_conservation(self):
        occ = AdaptiveSafeOccupancy(size=4, room_cap=1, headcount_guard=True)
        occ.counts[:] = 1
        occ.confidence_err[:] = np.array([0.005, 0.015, 0.002, 0.018])
        occ.people = 2.0
        vacant = occ.update(2.0, np.zeros(4), np.ones(4, dtype=bool), room_cap=1)
        self.assertEqual(int(vacant.sum()), 2)
        self.assertTrue(vacant[0] and vacant[2])

    def test_honest_boiler_invariant_and_speed(self):
        rng = np.random.default_rng(23)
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
            out1 = Path(tmp) / "p23_a.ipynb"
            out2 = Path(tmp) / "p23_b.ipynb"
            export(out1)
            export(out2)
            self.assertEqual(out1.read_bytes(), out2.read_bytes())
            code = [c for c in json.loads(out1.read_text(encoding="utf-8"))["cells"] if c["cell_type"] == "code"]
            self.assertEqual(
                "".join(code[-1]["source"]).strip(),
                "smart_buildings_inference_server.SmartBuildingsInferenceServer(TransferPolicy).run()",
            )
            notebook = load_controller(23, path=out1)(meta, spec)

        rng = np.random.default_rng(2323)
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
