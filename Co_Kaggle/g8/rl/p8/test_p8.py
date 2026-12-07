"""Policy invariants, fallback and strict benchmark-gate regressions."""
import copy
from dataclasses import replace
import json
import math
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np

from .checkpoint import BEST, load_candidate
from .evaluate import REFERENCE, fingerprint_files, report, run, validate_rows, verify_reference
from .model import LoadActor, Settings


def base():
    zones = [{"temp": 2, "damper": 2, "valve": 3},
             {"temp": 3, "damper": 4, "valve": 5}]
    return SimpleNamespace(
        fields={"comfort_mode_now": 0, "comfort_mode_soon": 1},
        comfort=(294., 297.),
        ahus=[{"zones": zones, "pressure": 0, "supply": 1,
               "run": 0, "outdoor": 4, "recirc": 6}],
        water_run=1, water_supply=7, water_pressure=8,
        _make_idle_actions=lambda: (np.full(9, -1., dtype=np.float32),
                                   np.zeros(2, dtype=np.int32)),
        _value=lambda obs, idx: float(obs[idx]) if idx is not None else math.nan,
        _outdoor_temperature=lambda obs, idx: 295 + 10 * obs[idx],
        _read_zone=lambda obs, z, band: (
            {"temperature_k": obs[z["temp"]],
             "heating_error_k": max(0., band[0] - obs[z["temp"]])}
            if math.isfinite(obs[z["temp"]]) else None),
    )


class P8Tests(unittest.TestCase):
    def test_severe_heat_escalates_and_boiler_resets(self):
        a = LoadActor(Mock())
        b = base()
        mild = a.apply(b, [1, 0, 294, 295, 255], {})
        severe = a.apply(b, [1, 0, 287, 280, 255], {})
        self.assertGreater(severe["continuous_action"][0], mild["continuous_action"][0])
        self.assertGreater(severe["continuous_action"][7], mild["continuous_action"][7])
        self.assertGreater(severe["continuous_action"][8], mild["continuous_action"][8])
        self.assertEqual(severe["continuous_action"][1], 1.)
        for action in (mild, severe):
            self.assertEqual(action["continuous_action"].dtype, np.float32)
            self.assertEqual(action["discrete_action"].dtype, np.int32)
            self.assertTrue(np.all(np.abs(action["continuous_action"]) <= 1.))
            np.testing.assert_array_equal(action["discrete_action"], [1, 1])

    def test_warm_capacity_escalation(self):
        a, b = LoadActor(Mock(), Settings(warm_escalation_only=False)), base()
        moderate = a.apply(b, [1, 0, 295, 298, 310], {})
        severe = a.apply(b, [1, 0, 301, 309, 310], {})
        self.assertGreater(severe["continuous_action"][0], moderate["continuous_action"][0])
        self.assertEqual(severe["discrete_action"][1], 0)
        self.assertEqual(severe["continuous_action"][3], -1.)
        self.assertEqual(severe["continuous_action"][5], -1.)

    def test_parent_fallback_and_ablations(self):
        parent = Mock()
        a, b = LoadActor(parent), base()
        for obs in ([1, 0, 295, float("nan"), 255],
                    [1, 0, 295, 295, float("nan")],
                    [1, 0, 295, 295, 285],
                    [1, 0, 290, 300, 310]):
            self.assertIs(a.apply(b, obs, {}), parent.apply.return_value)
        disabled = replace(a, cold_enabled=False, warm_enabled=False)
        self.assertIs(disabled.apply(b, [1, 0, 280, 290, 250], {}), parent.apply.return_value)

    def test_idle_and_standardized_weather(self):
        a, b = LoadActor(Mock()), base()
        idle = a.apply(b, [0, 0, 292, 295, 260], {})
        self.assertFalse(idle["discrete_action"].any())
        x = a.apply(b, [1, 0, 290, 300, 265], {})
        y = a.apply(b, [1, 0, 290, 300, -3], {})
        for k in x:
            np.testing.assert_array_equal(x[k], y[k])

    def test_settings_validation_and_checkpoint(self):
        with self.assertRaises(ValueError):
            Settings(heating_cap=float("nan"))
        self.assertIsInstance(load_candidate(BEST), LoadActor)

    def test_gate_only_accepts_complete_same_panel(self):
        ref = json.loads(REFERENCE.read_text(encoding="utf-8"))
        rows = copy.deepcopy(verify_reference(ref))
        self.assertFalse(report(ref, rows, "test")["meets_30_percent"])
        for r in rows:
            r["mean_loss"] *= .69
            r["loss_components"] = {k: v * .69 for k, v in r["loss_components"].items()}
        self.assertTrue(report(ref, rows, "test")["meets_30_percent"])
        with self.assertRaises(ValueError):
            report(ref, rows[:-1], "test")
        with self.assertRaises(ValueError):
            report(ref, rows[::-1], "test")
        rows[0]["steps"] = 8640
        with self.assertRaises(ValueError):
            report(ref, rows, "test")


    def test_reference_cannot_be_rescaled_or_replaced(self):
        ref = json.loads(REFERENCE.read_text(encoding="utf-8"))
        # An internally consistent but inflated P7 baseline must not relax
        # the fixed 30% target.
        bad = copy.deepcopy(ref)
        for row in bad["models"]["p7"]["scenarios"]:
            row["mean_loss"] *= 2
            row["loss_components"] = {k: 2 * v for k, v in row["loss_components"].items()}
        bad["models"]["p7"]["summary"]["mean_loss"] *= 2
        with self.assertRaisesRegex(ValueError, "pinned enhanced P7"):
            verify_reference(bad)
        # Formatting and unrelated models do not affect the canonical pin.
        ref["models"]["p9"] = {}
        self.assertEqual(len(verify_reference(ref)), 42)

    def test_partial_rows_reject_invalid_components(self):
        ref = json.loads(REFERENCE.read_text(encoding="utf-8"))
        baseline = verify_reference(ref)
        rows = copy.deepcopy(baseline[:2])
        validate_rows(rows, baseline, complete=False)
        rows[1]["loss_components"]["comfort"] = -1.
        rows[1]["mean_loss"] = sum(rows[1]["loss_components"].values())
        with self.assertRaisesRegex(ValueError, "loss components"):
            validate_rows(rows, baseline, complete=False)
        with self.assertRaises(ValueError):
            validate_rows(rows[:1], baseline)

    def test_fingerprint_changes_when_input_changes(self):
        with TemporaryDirectory() as tmp:
            p = Path(tmp) / "config.gin"
            q = Path(tmp) / "model.py"
            p.write_text("weather A")
            q.write_text("policy A")
            original = fingerprint_files([p, q])
            self.assertEqual(original, fingerprint_files([q, p]))
            p.write_text("weather B")
            self.assertNotEqual(original, fingerprint_files([p, q]))

    def test_resume_rejects_changed_runtime_and_preserves_seed_order(self):
        ref = json.loads(REFERENCE.read_text(encoding="utf-8"))
        baseline = verify_reference(ref)
        entries = [dict(s, config_path="unused") for s in ref["scenarios"]]

        class Pool:
            def __init__(self, *args, **kwargs):
                pass
            def __enter__(self):
                return self
            def __exit__(self, *exc):
                pass
            def map(self, callback, tasks):
                return map(callback, tasks)

        with TemporaryDirectory() as tmp:
            out = Path(tmp) / "out"
            args = SimpleNamespace(reference=REFERENCE, checkpoint=BEST, out=out,
                                   transfer_work=Path(tmp) / "transfer",
                                   workers=1, resume=False, replay_p7=False)
            from dataclasses import dataclass
            @dataclass(frozen=True)
            class Spec:
                name: str
                checkpoint: str
            def spec(name):
                return Spec(name, str(BEST))
            calls = []
            def episode(task):
                _, entry, _, steps, seed = task
                i = len(calls)
                self.assertIsNone(steps)
                self.assertEqual(entry["scenario"], baseline[i]["scenario"])
                self.assertEqual(seed, 42 + i)
                if i == 2:
                    raise RuntimeError("interrupted")
                calls.append(seed)
                return baseline[i]

            with patch("Co_Kaggle.g8.rl.p8.evaluate.ProcessPoolExecutor", Pool), \
                 patch("Co_Kaggle.g8.rl.p8.evaluate.runtime_fingerprint", return_value={"inputs": "a"}):
                with self.assertRaisesRegex(RuntimeError, "interrupted"):
                    run(args, episode, lambda *a, **kw: entries, spec)
            self.assertEqual(calls, [42, 43])
            args.resume = True
            with patch("Co_Kaggle.g8.rl.p8.evaluate.ProcessPoolExecutor", Pool), \
                 patch("Co_Kaggle.g8.rl.p8.evaluate.runtime_fingerprint", return_value={"inputs": "b"}):
                with self.assertRaisesRegex(ValueError, "Partial run protocol differs"):
                    run(args, episode, lambda *a, **kw: entries, spec)
            self.assertEqual(calls, [42, 43])
            def complete(task):
                _, entry, _, steps, seed = task
                i = len(calls)
                self.assertEqual(seed, 42 + i)
                self.assertEqual(entry["scenario"], baseline[i]["scenario"])
                calls.append(seed)
                row = copy.deepcopy(baseline[i])
                row["mean_loss"] *= .69
                row["loss_components"] = {k: v * .69 for k, v in row["loss_components"].items()}
                return row
            with patch("Co_Kaggle.g8.rl.p8.evaluate.ProcessPoolExecutor", Pool), \
                 patch("Co_Kaggle.g8.rl.p8.evaluate.runtime_fingerprint", return_value={"inputs": "a"}), \
                 patch("builtins.print"):
                # The first two baseline-quality rows and 40 improved rows
                # may miss the gate; the complete report must still be saved.
                try:
                    run(args, complete, lambda *a, **kw: entries, spec)
                except SystemExit as exc:
                    self.assertEqual(exc.code, 2)
            self.assertEqual(calls, list(range(42, 84)))
            result = json.loads((out / "report.json").read_text())
            self.assertEqual(len(result["rl"]), 42)

    def test_shared_boiler_preserves_untouched_parent_ahu(self):
        b = base()
        b.ahus.append({"zones": [{"temp": 5, "damper": 10, "valve": 11}],
                       "pressure": 9, "supply": 12, "run": 2,
                       "outdoor": 6, "recirc": None})
        b._make_idle_actions = lambda: (np.full(13, -1., dtype=np.float32),
                                        np.zeros(3, dtype=np.int32))
        c, d = b._make_idle_actions()
        c[7], c[8], c[10], c[11], c[12] = .8, .7, .4, .5, .6
        d[1], d[2] = 1, 1
        parent = Mock()
        parent.apply.return_value = {"continuous_action": c, "discrete_action": d}
        actor = LoadActor(parent, Settings(water_min_k=310., water_min_bar=.5))
        result = actor.apply(b, [1, 0, 294, 295, 260, 290, 285], {})
        for i in (7, 8, 10, 11, 12):
            self.assertEqual(result["continuous_action"][i], c[i])
        self.assertTrue(result["discrete_action"][1])
        self.assertEqual(d[0], 0)  # Parent arrays were not mutated.
        self.assertEqual(c[0], -1.)

    def test_export_loads_standalone(self):
        from .export import export
        from ..common.simulator import load_controller
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "p8.ipynb"
            export(BEST, path)
            policy = load_controller(23, path=path)
            self.assertEqual(policy.__name__, "TransferPolicy")


    def test_version_38_is_exact_export_of_reviewed_p8(self):
        from .export import export
        released = BEST.parents[3] / "submissions/submission-nb - Version 38.ipynb"
        with TemporaryDirectory() as tmp:
            regenerated = Path(tmp) / "regenerated.ipynb"
            export(BEST, regenerated)
            self.assertEqual(json.loads(released.read_text(encoding="utf-8")),
                             json.loads(regenerated.read_text(encoding="utf-8")))
            entrypoint = json.loads(released.read_text(encoding="utf-8"))["cells"][-1]
            self.assertEqual("".join(entrypoint["source"]).strip(),
                             "smart_buildings_inference_server.SmartBuildingsInferenceServer(TransferPolicy).run()")

    def test_version_38_gateway_actions_match_p8(self):
        from ..common.simulator import load_controller
        released = BEST.parents[3] / "submissions/submission-nb - Version 38.ipynb"
        meta = {
            "n_continuous_action": 9, "n_discrete_action": 2,
            "observation_field_names": [
                "comfort_mode_now", "comfort_mode_soon", "ahs_ahu_1_outside_air_temperature_sensor",
                *[f"VAV_{i}_zone_air_{suffix}" for i in (1, 2) for suffix in (
                    "temperature_sensor", "heating_temperature_setpoint_sensor",
                    "cooling_temperature_setpoint_sensor")],
            ],
            "temp_indices": [0], "pressure_indices": [1, 2],
            "recirculation_indices": [3], "water_indices": [4],
            "comfort_temp_window": [294., 297.], "eco_temp_window": [291., 300.],
            "morning_start_hour": 7, "evening_start_hour": 18,
            "ahu_zone_assignments": {"ahu_1": ["room_1", "room_2"]},
            "zone_action_indices": {
                "VAV_1": {"supply_air_damper_percentage_command": 5,
                          "reheat_valve_percentage_command": 6},
                "VAV_2": {"supply_air_damper_percentage_command": 7,
                          "reheat_valve_percentage_command": 8},
            },
        }
        baseline = load_controller(23)(meta, None)
        deployed = load_controller(23, path=released)(meta, None)
        actor = load_candidate()
        cases = [(260, 282, 283, 1, 0), (270, 291, 294, 0, 1),
                 (310, 306, 308, 1, 0), (285, 295, 296, 1, 0),
                 (310, 295, 296, 0, 0), (305, 290, 302, 1, 0),
                 (float("nan"), 295, 296, 1, 0), (260, 309, 285, 1, 0)]
        for outside, t1, t2, now, soon in cases:
            with self.subTest(outside=outside, t1=t1, t2=t2, now=now, soon=soon):
                obs = np.array([now, soon, outside, t1, 294, 297, t2, 294, 297],
                               dtype=np.float32)
                expected = actor.apply(baseline, obs, baseline.get_action(obs))
                actual = deployed.get_action(obs)
                self.assertEqual(set(expected), set(actual))
                for key in expected:
                    np.testing.assert_array_equal(actual[key], expected[key])

    def test_duplicate_training_candidates_do_not_consume_finalist_slots(self):
        from .train import distinct_candidates, variants
        candidates = distinct_candidates(variants(load_candidate()))
        names = [name for name, _ in candidates]
        self.assertIn("default", names)
        self.assertNotIn("cold_preheat", names)
        self.assertEqual(len(candidates),
                         len({(a.settings, a.cold_enabled, a.warm_enabled) for _, a in candidates}))


    def test_replaced_p7_checkpoint_rejected_even_if_candidate_matches(self):
        from .checkpoint import load_saved_candidate
        saved = json.loads(BEST.read_text(encoding="utf-8"))
        saved["p7"]["weather"]["warm_gain"] = .25
        with TemporaryDirectory() as tmp:
            p7 = Path(tmp) / "p7.json"
            p7.write_text(json.dumps(saved["p7"]))
            with patch("Co_Kaggle.g8.rl.p8.checkpoint.P7", p7):
                with self.assertRaisesRegex(ValueError, "P7 checkpoint changed"):
                    load_saved_candidate(saved)
