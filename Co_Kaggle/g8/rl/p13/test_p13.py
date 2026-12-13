"""Duty scheduling, lag guards, ablation and notebook reproducibility."""

import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np

from ..common.simulator import load_controller
from ..p8.test_p8 import base
from ..p10.checkpoint import load_policy as p10
from ..p10.model import ZoneResponse
from .checkpoint import load_policy
from .export import export

SUBMISSION = Path(__file__).resolve().parents[2] / "submissions/submission-nb - Version 43.ipynb"


def prime(actor, b, temperatures, steps):
    actor.baseline = b
    actor.day_steps = steps
    actor.arrived = True
    obs = np.array(temperatures, dtype=float)
    zones = b.ahus[0]["zones"]
    actor.response = ZoneResponse(obs, actor.initial_gain(b, zones))


class ControllerTest(unittest.TestCase):
    def test_defers_a_margin_only_start_after_first_hour(self):
        temps = [294.06, 295.]
        expected, actual = p10(), load_policy()
        be, ba = base(), base()
        for actor, baseline in ((expected, be), (actual, ba)):
            prime(actor, baseline, temps, 13)
        obs = [1, 0, *temps, 250.]
        old = expected.apply(be, obs, {})
        new = actual.apply(ba, obs, {})
        self.assertEqual(old["discrete_action"][0], 1)
        self.assertFalse(new["discrete_action"].any())
        for component in actual.response.pending:
            np.testing.assert_array_equal(component, 0.)

    def test_does_not_skip_recovery_or_a_real_violation(self):
        for temps, steps, now, soon, pres in (
            ([294.06, 295.], 0, 0, 1, 8),
            ([294.06, 295.], 5, 1, 0, 0),
            ([293.9, 295.], 13, 1, 0, 0),
        ):
            actor, b = load_policy(), base()
            prime(actor, b, temps, steps)
            actor.pre_steps = pres
            action = actor.apply(b, [now, soon, *temps, 250.], {})
            self.assertEqual(action["discrete_action"][0], 1)
            if action["discrete_action"][1]:
                self.assertEqual(action["continuous_action"][7], 1.0)

    def test_coasting_one_ahu_leaves_the_other_ahu_and_shared_heat_on(self):
        b = base()
        zones = b.ahus[0]["zones"]
        b.ahus = [dict(b.ahus[0], zones=zones[:1]),
                  dict(b.ahus[0], zones=zones[1:], pressure=9, supply=10, recirc=11, run=2)]
        b._make_idle_actions = lambda: (np.full(12, -1., dtype=np.float32), np.zeros(3, dtype=np.int32))
        a = load_policy()
        a.baseline, a.day_steps, a.arrived = b, 13, True
        temps = np.array([294.06, 291.0])
        a.response = ZoneResponse(temps, a.initial_gain(b, zones))
        result = a.apply(b, [1, 0, *temps, 255.], {})
        np.testing.assert_array_equal(result["discrete_action"], [0, 1, 1])
        self.assertEqual(result["continuous_action"][3], -1.)
        self.assertEqual(result["continuous_action"][7], 1.)
        self.assertEqual(a.response.pending[0][0], 0.)
        self.assertGreater(a.response.pending[0][1], 0.)

    def test_lagged_sensor_changes_only_pending_heat_exactly_once(self):
        a, b = load_policy(), base()
        prime(a, b, [293., 296.], 13)
        a.previous_valves = np.array([.15, 0.])
        a.previous_tank = 340.
        a.response.pending = (np.array([25., 35.]), np.array([.2, .4]))
        a.reconcile_pending_heat(b, 342.5)
        expected = 25. - min(.65, a.WATER * .15 * 10.)
        self.assertAlmostEqual(a.response.pending[0][0], expected)
        self.assertEqual(a.response.pending[0][1], 35.)
        np.testing.assert_array_equal(a.response.pending[1], [.2, .4])
        a.reconcile_pending_heat(b, 342.5)
        self.assertAlmostEqual(a.response.pending[0][0], expected)

    def test_invalid_sensor_and_instant_boiler_leave_prediction_unchanged(self):
        for observed in [350., 349.5, 309., np.nan]:
            a, b = load_policy(), base()
            prime(a, b, [292., 295.], 14)
            a.previous_valves = np.array([1., 1.])
            a.previous_tank = 340.
            a.response.pending = (np.array([25., 35.]), np.array([.2, .4]))
            a.reconcile_pending_heat(b, observed)
            np.testing.assert_array_equal(a.response.pending[0], [25., 35.])

    def test_ablated_controller_matches_p10_and_validates_heat_command(self):
        rng = np.random.default_rng(42)
        old, disabled = p10(), load_policy(coast=False, heat_feedback=False)
        old_meta, new_meta = base(), base()
        for step in range(240):
            obs = [int(step >= 12), 1, *rng.normal(294., 2., 2), rng.uniform(240., 320.)]
            expected = old.apply(old_meta, obs, {})
            actual = disabled.apply(new_meta, obs, {})
            for key in actual:
                np.testing.assert_array_equal(actual[key], expected[key])
            if actual["discrete_action"][1]:
                self.assertEqual(actual["continuous_action"][7], 1.)

    def test_export_is_reproducible_and_gateway_matches(self):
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
            out = Path(tmp) / "p13.ipynb"
            export(out)
            self.assertEqual(out.read_bytes(), SUBMISSION.read_bytes())
            code = [c for c in json.loads(out.read_text())["cells"] if c["cell_type"] == "code"]
            self.assertEqual("".join(code[-1]["source"]).strip(),
                             "smart_buildings_inference_server.SmartBuildingsInferenceServer(TransferPolicy).run()")
            notebook = load_controller(23, path=out)(meta, spec)
        rng = np.random.default_rng(42)
        for step in range(288):
            mode = int(36 <= step <= 240)
            obs = np.array([mode, 1, *rng.normal(294.5, 2., 2),
                            rng.uniform(250., 320.), rng.choice([337., 344., 350., np.nan]), 2.])
            expected = local.apply(baseline, obs, baseline.get_action(obs))
            deployed = notebook.get_action(obs)
            for key in expected:
                np.testing.assert_array_equal(deployed[key], expected[key])
            if deployed["discrete_action"][1]:
                self.assertEqual(deployed["continuous_action"][7], 1.)


if __name__ == "__main__":
    unittest.main()
