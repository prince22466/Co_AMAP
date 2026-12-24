"""Lightweight packaging and gateway entry-point checks. No simulator or test split is consumed."""
import json
import os
from pathlib import Path
import sys
import types
import unittest
from unittest.mock import patch

import numpy as np

try:
    from . import build
except ImportError:  # standalone discovery from this directory
    import build

# An archived research staging directory may be outside the main checkout.
REPO = Path(os.environ.get("V70_REPO", str(build.HERE.parents[3]))).resolve()
V68 = REPO / "Co_Kaggle/g8/submissions/submission-nb - Version 68.ipynb"
TITLE = "# Test V70 notebook\n"
FIXTURE = "class AdaptiveBuildingActor(AdaptiveBuildingActor):\n    marker = 'packaging-smoke-test'\n"


def load_through_gateway(nb):
    """Run both notebook code cells, intercepting only the inference server transport."""
    calls = []

    class Server:
        def __init__(self, policy_class):
            self.policy_class = policy_class

        def run(self):
            calls.append(self.policy_class)

    class Policy:
        def __init__(self, building_meta_data, action_spec):
            self.building_meta_data = building_meta_data
            self.action_spec = action_spec

    mod = types.ModuleType("kaggle_evaluation")
    mod.smart_buildings_inference_server = types.SimpleNamespace(Policy=Policy, SmartBuildingsInferenceServer=Server)
    # dataclasses must see the module they resolve annotations against.
    policy_module = types.ModuleType("_v70_packaging_test")
    with patch.dict(sys.modules, {"kaggle_evaluation": mod, policy_module.__name__: policy_module}):
        for c in nb["cells"]:
            if c["cell_type"] == "code":
                exec(compile("".join(c["source"]), "<test-notebook>", "exec"), policy_module.__dict__)
    if len(calls) != 1 or calls[0] is not policy_module.TransferPolicy:
        raise AssertionError("gateway must receive exactly one TransferPolicy")
    return calls[0]


def example_metadata():
    return dict(
        n_continuous_action=7, n_discrete_action=2,
        temp_indices=[0], pressure_indices=[1, 4], recirculation_indices=[2], water_indices=[3],
        comfort_temp_window=(294, 297), eco_temp_window=(289, 298),
        morning_start_hour=6, evening_start_hour=19,
        observation_field_names=[
            "hod_cos_000", "hod_sin_000", "dow_cos_000", "dow_sin_000",
            "ahs_ahu_1_outside_air_temperature_sensor", "hws_supply_water_temperature_sensor",
            "VAV_1_zone_air_temperature_sensor", "comfort_mode_now", "comfort_mode_soon",
            "num_occupants",
        ],
        ahu_zone_assignments={"ahu_1": ["room_1"]},
        zone_action_indices={"VAV_1": {
            "supply_air_damper_percentage_command": 5, "reheat_valve_percentage_command": 6,
        }},
    )


class BuildTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.baseline = V68.read_bytes()

    def test_baseline_pin_and_nondestructive_guard(self):
        with self.assertRaises(ValueError):
            build.render(self.baseline + b"\n", FIXTURE, TITLE)
        with self.assertRaises(ValueError):
            build.render(self.baseline, "", TITLE)

    def test_reproducibility_and_exact_prefix(self):
        a = build.render(self.baseline, FIXTURE, TITLE)
        self.assertEqual(a, build.render(self.baseline, FIXTURE, TITLE))
        old = json.loads(self.baseline); new = json.loads(a)
        self.assertEqual(old["cells"][2], new["cells"][2])
        self.assertEqual(old["metadata"], new["metadata"])
        self.assertEqual("".join(new["cells"][1]["source"]), "".join(old["cells"][1]["source"])+ "\n\n" + FIXTURE)
        self.assertTrue(all(not c.get("outputs") for c in new["cells"]))

    def test_policy_entry_and_unmodified_commands(self):
        # One-room, one-AHU fixture built from the public gateway metadata contract.
        metadata = example_metadata()
        old = load_through_gateway(json.loads(self.baseline))(metadata, None)
        new = load_through_gateway(json.loads(build.render(self.baseline, FIXTURE, TITLE)))(metadata, None)
        self.assertEqual(new.actor.marker, "packaging-smoke-test")
        for t in range(12):
            hod, dow = 2*np.pi*(10+t/12)/24, 2*np.pi*2/7
            obs = np.array([np.cos(hod), np.sin(hod), np.cos(dow), np.sin(dow),
                            270., 350., 295., 1., 1., 1.], dtype=np.float32)
            a, b = old.get_action(obs.copy()), new.get_action(obs.copy())
            self.assertEqual(set(a), {"continuous_action", "discrete_action"})
            self.assertEqual(set(a), set(b))
            for k in a:
                self.assertEqual(a[k].dtype, b[k].dtype)
                np.testing.assert_array_equal(a[k], b[k])


if __name__ == "__main__":
    unittest.main()
