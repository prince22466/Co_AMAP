"""Contract, thermodynamics, and exact parity at the candidate entry point."""

import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest

import numpy as np

from ..common.simulator import load_controller
from ..p8.test_p8 import base
from ..p10.checkpoint import load_policy as load_p10
from ..p11.checkpoint import load_policy as load_p11
from .checkpoint import load_policy
from .evaluate import measured_bill, summarize
from .export import export

HERE = Path(__file__).resolve().parent
SUBMISSION = HERE.parents[1] / "submissions/submission-nb - Version 42.ipynb"


def water_probe(actor, instant=False):
    """One heat decision, two coils, zero header resistance; kW, not a score."""
    b = base()
    b.fields["hws_supply_water_temperature_sensor"] = 5
    obs = [1, 0, 291.0, 294.2, 255.0, 350.0]
    act = actor.apply(b, obs, {})
    if act["discrete_action"].tolist() != [1, 1]:
        raise AssertionError("Fixture should ask for heat")
    c = act["continuous_action"].astype(float)
    requested = 330.0 + 20.0 * c[7]
    actual = requested if instant else max(requested, obs[5] - 0.5)
    mixed = obs[4] + (1 + c[6]) / 2 * (np.mean(obs[2:4]) - obs[4])
    supply = min(295.0 + 10.0 * c[1], mixed)
    air = 1.2 * 1.006 * 2.0 * np.sqrt((1 + c[0]) / 2) * np.maximum(0.1, (1 + c[[2, 4]]) / 2)
    water = 1000.0 * 4.18 * 0.108 * np.sqrt(10.0 * (1 + c[8])) / 3600.0 * (1 + c[[3, 5]]) / 2
    delivered = np.minimum(water * (actual - supply), air * (308.15 - supply))
    ret = actual - delivered.sum() / water.sum()
    billed = water.sum() * max(0.0, requested - ret)
    metered = water.sum() * max(0.0, actual - ret)
    return requested, delivered, billed, metered


class ControllerTests(unittest.TestCase):
    def test_hot_tank_and_instant_supply(self):
        _, ref, _, _ = water_probe(load_p10())
        _, _, billed, metered = water_probe(load_p11())
        self.assertGreater(metered - billed, 15.0)
        self.assertLess(water_probe(load_p11(), True)[1][1], ref[1] / 2)
        for instant in (False, True):
            target, heat, billed, metered = water_probe(load_policy(), instant)
            self.assertEqual(target, 350.0)
            self.assertAlmostEqual(billed, metered)
            self.assertAlmostEqual(metered, heat.sum())
            np.testing.assert_allclose(heat, ref, rtol=1e-5)

    def test_mixed_load_stop_heating_the_hot_zone(self):
        obs = [1, 0, 294.0, 298.0, 310.0]
        before, after = load_p10(), load_policy()
        old = before.apply(base(), obs, {})
        new = after.apply(base(), obs, {})
        self.assertEqual(old["continuous_action"][1], 1.0)
        self.assertLess(new["continuous_action"][1], 0.1)
        self.assertEqual(new["continuous_action"][7], 1.0)
        idle = np.array(obs[2:4])
        for actor, hot_bound in ((before, 298.6), (after, 296.93)):
            intercept, conductance = actor.response.pending
            result = (idle + 0.39 * intercept) / (1 + 0.39 * conductance)
            if actor is before:
                self.assertGreater(result[1], hot_bound)
            else:
                self.assertLess(result[1], hot_bound)
                self.assertGreater(result[0], 294.07)

    def test_warmer_supply_has_no_fan_or_ventilation_change(self):
        obs = [1, 0, 295.0, 297.0, 308.0]
        before, after = load_p10(), load_policy()
        old = before.apply(base(), obs, {})["continuous_action"]
        new = after.apply(base(), obs, {})["continuous_action"]
        self.assertGreater(new[1], old[1])
        np.testing.assert_array_equal(new[[0, 2, 4, 6]], old[[0, 2, 4, 6]])
        self.assertLessEqual(new[8], old[8])
        self.assertEqual(after.accepted, 1)

    def test_room_estimates_are_keyed_to_sensor_order(self):
        try:
            import cv2  # noqa: F401
        except ImportError:
            self.skipTest("OpenCV not installed")
        b = base()
        b.fields.update({"VAV_1_zone_air_temperature_sensor": 2, "VAV_2_zone_air_temperature_sensor": 3})
        b.building_meta_data = {"zone_map": [[0, 1, 0, 0], [1, 1, 1, 1]]}
        ordered = [{"temperature": 2}, {"temperature": 3}]
        np.testing.assert_array_equal(load_policy().room_areas(b, ordered[::-1]), [2, 1])
        self.assertIsNone(load_policy().room_areas(b, ordered[:1]))

    def test_export_is_exact_and_action_matches_local_actor(self):
        meta = dict(
            n_continuous_action=9, n_discrete_action=2,
            observation_field_names=["comfort_mode_now", "comfort_mode_soon",
                                     "VAV_1_zone_air_temperature_sensor", "VAV_2_zone_air_temperature_sensor",
                                     "ahs_ahu_1_outside_air_temperature_sensor",
                                     "hws_supply_water_temperature_sensor", "num_occupants"],
            temp_indices=[1], pressure_indices=[0, 8], recirculation_indices=[6], water_indices=[7],
            comfort_temp_window=[294, 297], eco_temp_window=[289, 298],
            morning_start_hour=6, evening_start_hour=19,
            ahu_zone_assignments={"ahu_1": ["room_2", "room_1"]},
            zone_action_indices={f"VAV_{i}": {"supply_air_damper_percentage_command": 2*i,
                                              "reheat_valve_percentage_command": 2*i+1}
                                 for i in (1, 2)},
        )
        spec = {"continuous_action": np.zeros(9), "discrete_action": np.zeros(2)}
        local = load_policy()
        baseline = load_controller(23)(meta, spec)
        with TemporaryDirectory() as tmp:
            out = Path(tmp) / "p12.ipynb"
            export(out)
            self.assertEqual(out.read_bytes(), SUBMISSION.read_bytes())
            code = [c for c in json.loads(out.read_text())["cells"] if c["cell_type"] == "code"]
            self.assertEqual("".join(code[-1]["source"]).strip(),
                             "smart_buildings_inference_server.SmartBuildingsInferenceServer(TransferPolicy).run()")
            notebook = load_controller(23, path=out)(meta, spec)
        rng = np.random.default_rng(42)
        for step in range(288):
            mode = int(36 <= step <= 240)
            obs = np.array([mode, 1, *rng.normal(295.0, 2.0, 2),
                            rng.uniform(250.0, 321.0), rng.choice([310.0, 349.0, np.nan]), 2.0])
            expected = local.apply(baseline, obs, baseline.get_action(obs))
            deployed = notebook.get_action(obs)
            for key in expected:
                np.testing.assert_array_equal(deployed[key], expected[key])
            if local.response is not None and deployed["discrete_action"][1]:
                self.assertEqual(deployed["continuous_action"][7], 1.0)
        self.assertGreater(local.accepted, 0)

    def test_measured_bill_never_mutates_plant(self):
        def original(obj, ret):
            return max(0, obj._supply_water_temperature_setpoint - ret) + obj.storage_term

        plant = SimpleNamespace(_current_temperature=349.5, _supply_water_temperature_setpoint=310.0,
                                storage_term=-0.1)
        self.assertAlmostEqual(measured_bill(original)(plant, 330), 19.4)
        self.assertEqual(plant._supply_water_temperature_setpoint, 310.0)

    def test_summary_rejects_missing_policy_rows(self):
        with self.assertRaises(ValueError):
            summarize([], ["stock"])


if __name__ == "__main__":
    unittest.main()
