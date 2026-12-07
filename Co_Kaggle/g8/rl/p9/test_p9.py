"""Controller safety, pinned baseline, export and gate tests."""
import copy
from dataclasses import dataclass, replace
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock, patch
from types import SimpleNamespace
from contextlib import redirect_stdout
from io import StringIO
import numpy as np
from ..p8.test_p8 import base
from ..p8.evaluate import REFERENCE, verify_reference
from .checkpoint import BEST, load_candidate
from .evaluate import report, run, validate_replay_rows
from .export import export
from .model import PlantActor, Settings
from .train import screen, variants


def actor():
    parent = Mock()
    parent.apply.return_value = {"continuous_action": np.full(9,-1.,dtype=np.float32),
                                 "discrete_action": np.zeros(2,dtype=np.int32)}
    return PlantActor(parent)


class P9Tests(unittest.TestCase):
    def test_cold_priority(self):
        a,b=replace(actor(),settings=Settings(cold_capacity=1.2)),base()
        weak=a.apply(b,[1,0,294.,293.,255.],{})
        strong=a.apply(b,[1,0,282.,293.,255.],{})
        self.assertGreater(strong["continuous_action"][0],weak["continuous_action"][0])
        self.assertGreater(strong["continuous_action"][3],strong["continuous_action"][5])
        self.assertEqual(strong["discrete_action"][1],1)
        self.assertEqual(strong["continuous_action"][7],1.)
        for out in (weak,strong):
            self.assertEqual(out["continuous_action"].dtype,np.float32)
            self.assertEqual(out["discrete_action"].dtype,np.int32)
            self.assertTrue(np.all(np.abs(out["continuous_action"])<=1.))

    def test_no_heating_and_cooling_coil_together(self):
        a,b=actor(),base()
        mixed=a.apply(b,[1,0,288.,301.,260.],{})
        self.assertEqual(mixed["continuous_action"][1],1.)
        self.assertEqual(mixed["continuous_action"][5],-1.)

    def test_warm_idle_and_economizer(self):
        a,b=replace(actor(),settings=Settings(warm_enabled=True)),base()
        off=a.apply(b,[0,0,302.,305.,310.],{})
        self.assertFalse(off["discrete_action"].any())
        cool=a.apply(b,[1,0,301.,300.,272.],{})
        self.assertLess(cool["continuous_action"][6],.4)
        self.assertEqual(cool["discrete_action"][1],0)

    def test_fallback(self):
        a,b=actor(),base()
        for obs in ([1,0,295,295,285], [1,0,290,300,310],
                    [1,0,295,float("nan"),255], [float("nan"),0,295,295,255]):
            self.assertIs(a.apply(b,obs,{}),a.parent.apply.return_value)
        disabled=replace(a,settings=Settings(cold_enabled=False,warm_enabled=False))
        self.assertIs(disabled.apply(b,[1,0,283,283,250],{}),a.parent.apply.return_value)

    def test_invalid_settings_parent(self):
        self.assertIsInstance(load_candidate(),PlantActor)
        with self.assertRaises(ValueError):
            Settings(cold_capacity=float("nan"))
        with self.assertRaises(ValueError):
            Settings(heat_gain=True)
        with TemporaryDirectory() as tmp:
            path=Path(tmp)/"bad.json"
            saved=json.loads(BEST.read_bytes())
            saved["p8_sha256"]="wrong"
            path.write_text(json.dumps(saved))
            with self.assertRaises(ValueError):
                load_candidate(path)

    def test_paired_gate(self):
        reference=json.loads(REFERENCE.read_bytes())
        baseline=copy.deepcopy(verify_reference(reference))
        rows=copy.deepcopy(baseline)
        self.assertFalse(report(reference,baseline,rows)["meets_30_percent"])
        for r in rows:
            r["mean_loss"]*=.69
            r["loss_components"]={k:v*.69 for k,v in r["loss_components"].items()}
        self.assertTrue(report(reference,baseline,rows)["meets_30_percent"])
        for bad in (rows[:-1],rows[::-1]):
            with self.assertRaises(ValueError):
                report(reference,baseline,bad)
        rows[0]["steps"]=8640
        with self.assertRaises(ValueError):
            report(reference,baseline,rows)

    def test_export_action_parity(self):
        from ..common.simulator import load_controller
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
        with TemporaryDirectory() as tmp:
            path=Path(tmp)/"p9.ipynb"
            export(BEST,path)
            deployed = load_controller(23, path=path)(meta, None)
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

    def test_shared_boiler_and_parent_actions_preserved(self):
        b = base()
        b.ahus.append({"zones": [{"temp": 5, "damper": 10, "valve": 11}],
                       "pressure": 9, "supply": 12, "run": 2,
                       "outdoor": 6, "recirc": None})
        c = np.full(13, -1., dtype=np.float32)
        d = np.zeros(3, dtype=np.int32)
        c[7], c[8], c[10], c[11], c[12] = .8, .7, .4, .5, .6
        d[1], d[2] = 1, 1
        a = replace(actor(), settings=Settings(water_min_k=310., water_min_bar=1.))
        a.parent.apply.return_value = {"continuous_action": c, "discrete_action": d}
        result = a.apply(b, [1, 0, 294, 295, 260, 290, 285], {})
        for i in (7, 8):
            self.assertGreaterEqual(result["continuous_action"][i], c[i])
        for i in (9, 10, 11, 12):
            self.assertEqual(result["continuous_action"][i], c[i])
        self.assertEqual(result["discrete_action"][1], 1)
        self.assertEqual(result["discrete_action"][2], 1)
        self.assertEqual(c[0], -1.)
        self.assertEqual(d[0], 0)

    def test_run_resume_preserves_checkpoint_and_row_identity(self):
        protocol = verify_reference(json.loads(REFERENCE.read_bytes()))
        entries = [dict(s, config_path="unused") for s in
                   json.loads(REFERENCE.read_bytes())["scenarios"]]

        @dataclass(frozen=True)
        class Spec:
            name: str
            checkpoint: str = ""

        class Pool:
            def __init__(self, *args, **kwargs): pass
            def __enter__(self): return self
            def __exit__(self, *args): pass
            def map(self, fn, tasks): return map(fn, tasks)

        calls = []
        def replay(task):
            _, entry, model, steps, seed = task
            self.assertIsNone(steps)
            self.assertEqual(entry["scenario"], protocol[seed-42]["scenario"])
            calls.append((model.name, seed))
            if model.name == "p9" and seed == 44 and not args.resume:
                raise RuntimeError("simulated interruption")
            row = copy.deepcopy(protocol[seed-42])
            if model.name == "p9":
                row["mean_loss"] *= .69
                row["loss_components"] = {k: v*.69 for k,v in row["loss_components"].items()}
            return row

        with TemporaryDirectory() as tmp:
            out = Path(tmp)/"out"
            out.mkdir()
            args = SimpleNamespace(out=out, transfer_work=Path(tmp)/"transfer",
                                   checkpoint=BEST, workers=1, resume=False)
            kwargs = dict(runner=replay, discover=lambda *a, **k: entries,
                          resolve=Spec, pool_type=Pool)
            with patch("Co_Kaggle.g8.rl.p9.evaluate.provenance", return_value={"test": True}), redirect_stdout(StringIO()):
                with self.assertRaisesRegex(RuntimeError, "interruption"):
                    run(args, **kwargs)
                self.assertFalse((out/"report.json").exists())
                partial = out/"p9_partial.json"
                prior = json.loads(partial.read_bytes())
                self.assertEqual([r["seed"] for r in prior["rows"]], [42,43])
                prior["rows"][0]["seed"] = 99
                partial.write_text(json.dumps(prior))
                args.resume = True
                with self.assertRaisesRegex(ValueError, "model/seed"):
                    run(args, **kwargs)
                prior["rows"][0]["seed"] = 42
                partial.write_text(json.dumps(prior))
                calls.clear()
                run(args, **kwargs)
                self.assertEqual(calls, [("p9", i) for i in range(44,84)])
                self.assertTrue(json.loads((out/"report.json").read_bytes())["meets_30_percent"])

    def test_training_rejects_invalid_components(self):
        class Pool:
            def map(self, fn, tasks):
                return [{"scenario": case, "steps": steps, "terminated": False,
                         "truncated": False, "full_episode": False,
                         "mean_loss": .1, "loss_components": {
                             "comfort": -.1, "energy": .2, "carbon": 0.}}
                        for _, case, steps, _, _ in tasks]
        with TemporaryDirectory() as tmp:
            case = "building_train_1/fairbanks_1"
            with self.assertRaisesRegex(ValueError, "loss components"):
                screen(Pool(), Path(tmp), variants(load_candidate())[:1],
                       [case], {case:44}, 3, Path(tmp)/"screen.json")

    def test_export_rejects_checkpoint_as_output(self):
        with TemporaryDirectory() as tmp:
            path = Path(tmp)/"best.json"
            path.write_bytes(BEST.read_bytes())
            with self.assertRaises(ValueError):
                export(path, path)
            self.assertEqual(path.read_bytes(), BEST.read_bytes())

    def test_export(self):
        with TemporaryDirectory() as tmp:
            export(BEST,Path(tmp)/"p9.ipynb")


if __name__ == "__main__":
    unittest.main()
