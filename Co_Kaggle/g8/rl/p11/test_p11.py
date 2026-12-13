"""Tank reset, gateway parity and the full-episode acceptance criterion."""

import hashlib
import json
import math
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np

from ..common.simulator import load_controller, validate_action
from ..common.transfer.benchmark import notebook_policy
from ..p8.test_p8 import base
from ..p10.checkpoint import load_policy as load_p10
from . import evaluate
from .checkpoint import load_policy
from .export import export

SENSOR = "hws_supply_water_temperature_sensor"


class TankTests(unittest.TestCase):
    def test_missing_cold_and_invalid_sensor_use_p10(self):
        for tank in (None, float("nan"), 339, 400, 0):
            b = base()
            if tank is not None:
                b.fields[SENSOR] = 5
            obs = [1, 0, 291, 294, 250, tank]
            expected = load_p10().apply(b, obs, {})
            actual = load_policy().apply(b, obs, {})
            for key in actual:
                np.testing.assert_array_equal(actual[key], expected[key])

    def test_draw_and_recharge(self):
        b = base()
        b.fields[SENSOR] = 5
        actor = load_policy()
        for tank, command in ((350, -1), (347, -1), (346.5, 1)):
            action = actor.apply(b, [1, 0, 290, 291, 250, tank], {})
            self.assertEqual(action["discrete_action"][b.water_run], 1)
            self.assertEqual(action["continuous_action"][b.water_supply], command)
        idle = actor.apply(b, [0, 0, 294, 295, 250, 349], {})
        self.assertEqual(idle["discrete_action"][b.water_run], 0)
        self.assertEqual(idle["continuous_action"][b.water_supply], 1)

    def test_partial_coil_keeps_heat_and_capped_coil_gets_reserve(self):
        b = base()
        obs = [1, 0, 291, 294.2, 255, 349]
        b.fields[SENSOR] = 5

        def flows(actor):
            action = actor.apply(b, obs, {})["continuous_action"]
            return np.sqrt((action[8] + 1) / 2) * (action[[3, 5]] + 1) / 2

        old, new = flows(load_p10()), flows(load_policy())
        self.assertGreater(new[0], old[0])
        self.assertGreater(old[1], 0)
        supply = .7 * np.mean(obs[2:4]) + .3 * obs[4]
        self.assertAlmostEqual(new[1] * (349 - supply), old[1] * (350 - supply), places=5)

    def test_submission_code_matches_export(self):
        def code(path):
            cells = json.loads(path.read_text(encoding="utf-8"))["cells"]
            return ["".join(c["source"]) for c in cells if c["cell_type"] == "code"]

        submission = evaluate.HERE.parents[1] / "submissions/submission-nb - Version 41.ipynb"
        self.assertEqual(code(submission), code(evaluate.HERE / "results/p11.ipynb"))

    def test_gateway_parity(self):
        meta = dict(
            n_continuous_action=9, n_discrete_action=2,
            observation_field_names=["comfort_mode_now", "comfort_mode_soon",
                                     "VAV_1_zone_air_temperature_sensor", "VAV_2_zone_air_temperature_sensor",
                                     "ahs_ahu_1_outside_air_temperature_sensor", SENSOR, "num_occupants"],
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
        b = load_controller(23)(meta, spec)
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "p11.ipynb"
            export(path)
            released = evaluate.HERE / "results/p11.ipynb"
            self.assertEqual(path.read_text(encoding="utf-8"), released.read_text(encoding="utf-8"))
            notebook = load_controller(23, path=path)(meta, spec)
            with self.assertRaises(ValueError):
                export(path)
        # Follow the policy selected by the final Kaggle cell.
        version41 = notebook_policy(41)(meta, spec)
        for tank in (350, 347, 346.5, 349, np.nan):
            obs = np.array([1, 1, 291, 294, 255, tank, 3], np.float32)
            expected = local.apply(b, obs, b.get_action(obs))
            for policy in (notebook, version41):
                actual = validate_action(policy.get_action(obs), spec)
                for key in actual:
                    np.testing.assert_array_equal(actual[key], expected[key])


class EvaluationTests(unittest.TestCase):
    def test_rejects_incomplete_or_unpaired_runs(self):
        rows = [dict(row, model="p11") for row in json.loads(
            evaluate.REFERENCE.read_text(encoding="utf-8"))["rl"]]
        self.assertFalse(evaluate.report(rows)["meets_20_percent"])
        for bad in (rows[:-1], rows[::-1], rows[:-1] + [dict(rows[-1], steps=1728)]):
            with self.assertRaises(ValueError):
                evaluate.report(bad)

    def test_acceptance_at_twenty_percent(self):
        baseline = json.loads(evaluate.REFERENCE.read_text(encoding="utf-8"))["rl"]
        target = 0.8 * (math.fsum(row["mean_loss"] for row in baseline) / len(baseline))
        for loss, passes in ((target, True), (target + 1e-10, False)):
            rows = [dict(row, model="p11", mean_loss=loss,
                         loss_components=dict(comfort=0., energy=loss, carbon=0.))
                    for row in baseline]
            self.assertEqual(evaluate.report(rows)["meets_20_percent"], passes)

    def test_published_results_and_inputs(self):
        stored = json.loads((evaluate.HERE / "results/full.json").read_text(encoding="utf-8"))
        inputs = stored.pop("inputs")
        for name, digest in inputs["sha256_lf"].items():
            data = (evaluate.HERE.parent / name).read_bytes().replace(b"\r\n", b"\n")
            self.assertEqual(hashlib.sha256(data).hexdigest(), digest, name)
        self.assertEqual(evaluate.report(stored["rl"]), stored)
        self.assertTrue(stored["meets_20_percent"])
