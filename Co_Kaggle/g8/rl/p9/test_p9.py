"""Controller safety, pinned baseline, export and gate tests."""
import copy
from dataclasses import replace
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock
import numpy as np
from ..p8.test_p8 import base
from ..p8.evaluate import REFERENCE, verify_reference
from .checkpoint import BEST, load_candidate
from .evaluate import report
from .export import export
from .model import PlantActor, Settings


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

    def test_export(self):
        with TemporaryDirectory() as tmp:
            export(BEST,Path(tmp)/"p9.ipynb")


if __name__ == "__main__":
    unittest.main()
