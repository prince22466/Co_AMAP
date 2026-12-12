"""Regression tests for the delay model, actuator bounds and paired criterion."""

import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock, patch

import numpy as np

from ..common.simulator import load_controller, validate_action
from ..p8.test_p8 import base
from . import evaluate
from .checkpoint import load_policy
from .diagnose import lag_errors
from .export import export
from .model import Departures, PredictiveActor, ZoneResponse


class ControllerTests(unittest.TestCase):
    def test_diagnostic_recovers_delay_between_command_and_returned_reading(self):
        dampers = np.random.default_rng(42).uniform(0.1, 1, (440, 2))
        readings = np.full_like(dampers, 297.)
        # A command at i first appears in the input to decision i+2.
        readings[2:] -= 3 * dampers[:-2]
        errors = dict(lag_errors(readings, dampers))
        self.assertLess(errors[1], 1e-10)
        self.assertGreater(min(errors[0], errors[2]), 0.1)

    def test_pending_heat_is_not_learned_as_a_zero_response(self):
        x = np.array([294.0])
        response = ZoneResponse(x, np.array([0.5]))
        response.predict(x)
        response.pending = (np.array([299.0]), np.array([1.0]))
        current, idle = response.predict(x)
        np.testing.assert_allclose(current, [294 + 2.5 / 1.5])
        self.assertLess(idle[0], current[0])
        self.assertEqual(response.gain[0], 0.5)
        response.pending = (np.zeros(1), np.zeros(1))
        response.predict(current)
        self.assertAlmostEqual(response.gain[0], 0.5)

    def test_departures_require_two_count_drops_and_matching_heat_signals(self):
        tracker = Departures(3)
        stable = np.full(3, True)

        def sample(n, pulse=0.0):
            return tracker.update(n, np.array([pulse, 0., 0.]), stable).tolist()

        sample(6)
        for n in (6, 5, 4):
            sample(n)
            sample(n, -0.07)
            self.assertEqual(sample(n), [n == 4, False, False])
        self.assertFalse(any(sample(5)))

    def test_same_drop_cannot_vacate_multiple_zones(self):
        tracker = Departures(5)
        for n in (10, 9, 8):
            for pulse in (0., -0.07, 0.):
                tracker.update(n, np.array([pulse, pulse, 0., 0., 0.]), np.ones(5, bool))
        self.assertEqual(sum(tracker.counts), 2)
        self.assertLessEqual(sum(tracker.counts == 2), 1)

    def test_invalid_sensor_drops_history_and_hands_off_to_parent(self):
        b = base()
        fallback = Mock()
        actor = PredictiveActor(fallback)
        actor.apply(b, [1, 0, 291, 294, 250], {})
        obs = [1, 0, 291, np.nan, 250]
        self.assertIs(actor.apply(b, obs, {}), fallback.apply.return_value)
        fallback.apply.assert_called_once_with(b, obs, {})
        self.assertIsNone(actor.response)

    def test_preheat_and_reset_on_new_building(self):
        b = base()
        policy = load_policy()
        obs = [0, 1, 291, 294, 255]
        for _ in range(8):
            self.assertFalse(policy.apply(b, obs, {})["discrete_action"].any())
        action = policy.apply(b, obs, {})
        np.testing.assert_array_equal(action["discrete_action"], [1, 1])
        self.assertTrue(action["continuous_action"][b.water_supply] == 1.0)
        self.assertFalse(policy.apply(base(), obs, {})["discrete_action"].any())

    def test_cooling_has_no_unneeded_reheat(self):
        action = load_policy().apply(base(), [1, 1, 301, 296, 310], {})
        np.testing.assert_array_equal(action["discrete_action"], [1, 0])
        self.assertEqual(action["continuous_action"][1], -1.)
        np.testing.assert_array_equal(action["continuous_action"][[3, 5]], [-1., -1.])

    def test_standalone_gateway_actions_match_local_policy(self):
        meta = dict(
            n_continuous_action=9, n_discrete_action=2,
            observation_field_names=["comfort_mode_now", "comfort_mode_soon",
                                     "VAV_1_zone_air_temperature_sensor", "VAV_2_zone_air_temperature_sensor",
                                     "ahs_ahu_1_outside_air_temperature_sensor", "num_occupants"],
            temp_indices=[1], pressure_indices=[0, 8], recirculation_indices=[6], water_indices=[7],
            comfort_temp_window=[294, 297], eco_temp_window=[289, 298],
            morning_start_hour=6, evening_start_hour=19,
            ahu_zone_assignments={"ahu_1": ["room_2", "room_1"]},
            zone_action_indices={f"VAV_{i}": {"supply_air_damper_percentage_command": 2*i,
                                              "reheat_valve_percentage_command": 2*i+1}
                                 for i in (1, 2)},
            zone_map=np.tile([0, 1, 0, 0], (1000, 1)),
        )
        spec = {"continuous_action": np.zeros(9), "discrete_action": np.zeros(2)}
        local = load_policy()
        b = load_controller(23)(meta, spec)
        gains = local.initial_gain(b, b.ahus[0]["zones"])
        self.assertLess(gains[0], gains[1])
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "p10.ipynb"
            export(path)
            released = evaluate.HERE / "results/p10.ipynb"
            self.assertEqual(path.read_text(encoding="utf-8"), released.read_text(encoding="utf-8"))
            notebook = load_controller(23, path=path)(meta, spec)
            with self.assertRaises(ValueError):
                export(path)
        submission = evaluate.HERE.parents[1] / "submissions/submission-nb - Version 40.ipynb"
        version40 = load_controller(40, path=submission)(meta, spec)
        for values in ([[0, 1, 290, 295, 251, 0]] * 12 + [[1, 1, 293, 302, 294, 4]] * 86
                       + [[1, 0, 305, 312, 320, 2], [1, 0, 294, 295, np.nan, 1]]):
            obs = np.array(values, np.float32)
            expected = local.apply(b, obs, b.get_action(obs))
            for name, policy in (("export", notebook), ("Version 40", version40)):
                actual = validate_action(policy.get_action(obs), spec)
                for key in actual:
                    np.testing.assert_array_equal(actual[key], expected[key], err_msg=f"{name} {key}")


class EvaluationTests(unittest.TestCase):
    def test_published_result_reconciles_with_rows_and_policy_sources(self):
        stored = json.loads((evaluate.HERE / "results/full.json").read_text(encoding="utf-8"))
        inputs = stored.pop("inputs")
        for name, digest in inputs["sha256_lf"].items():
            data = (evaluate.HERE.parent / name).read_bytes().replace(b"\r\n", b"\n")
            self.assertEqual(hashlib.sha256(data).hexdigest(), digest, name)
        actual = evaluate.report(stored["baseline"], stored["rl"], evaluate.FULL_STEPS)
        self.assertEqual(actual, stored)
        self.assertTrue(actual["meets_40_percent"])

    def rows(self, model, loss, steps=8641):
        return [dict(case, model=model, steps=steps, full_episode=steps == 8641,
                     terminated=steps == 8641, truncated=False, mean_loss=loss,
                     loss_components=dict(comfort=loss, energy=0., carbon=0.))
                for case in evaluate.manifest()]

    def test_only_a_complete_40_percent_reduction_passes(self):
        baseline = self.rows("p9", 1.)
        self.assertTrue(evaluate.report(baseline, self.rows("p10", .60), 8641)["meets_40_percent"])
        self.assertFalse(evaluate.report(baseline, self.rows("p10", .601), 8641)["meets_40_percent"])
        self.assertFalse(evaluate.report(self.rows("p9", 1., 1728), self.rows("p10", .1, 1728),
                                         1728)["meets_40_percent"])

    def test_rejects_bad_pairs(self):
        baseline = self.rows("p9", 1.)
        for change in (dict(seed=500), dict(mean_loss=.5), dict(terminated=False),
                       dict(steps=1728), dict(truncated=True), dict(model="p9"), dict(source="unknown")):
            candidate = self.rows("p10", .4)
            candidate[-1].update(change)
            with self.subTest(change=change), self.assertRaises(ValueError):
                evaluate.report(baseline, candidate, 8641)
        with self.assertRaises(ValueError):
            evaluate.report(baseline[:-1], self.rows("p10", .4)[:-1], 8641)

    def test_idle_prefix_has_no_percentage_and_cannot_pass(self):
        result = evaluate.report(self.rows("p9", 0., 2), self.rows("p10", .01, 2), 2)
        self.assertIsNone(result["reduction"])
        self.assertFalse(result["meets_40_percent"])
        with self.assertRaises(ValueError):
            evaluate.report(self.rows("p9", 0.), self.rows("p10", 0.), 8641)

    def test_resume_rejects_changed_inputs_or_swapped_model(self):
        with TemporaryDirectory() as tmp, patch.object(evaluate, "scenarios", return_value=[]), \
                patch.object(evaluate, "fingerprint", return_value={"version": 1}):
            progress = Path(tmp) / "progress.json"
            for version, model in ((2, "p9"), (1, "p10")):
                evaluate.save_json(progress, dict(inputs={"version": version}, steps=8641,
                                                   rows={"p9-0": self.rows(model, 1.)[0]}))
                with self.assertRaises(ValueError):
                    evaluate.evaluate(Path(tmp), 1, 8641, True)


if __name__ == "__main__":
    unittest.main()
