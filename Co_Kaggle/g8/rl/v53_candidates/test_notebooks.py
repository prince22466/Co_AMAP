"""Cross-version checks through the submitted notebook entrypoints."""
import ast
import json
from types import SimpleNamespace
import unittest

import numpy as np

from ..common.simulator import validate_action
from .compare import paired_summary
from .harness import LABELS, baseline_notebook, controller_cell, load_candidate, notebook_path, serialized


def fixture():
    """Two zones and one AHU with the actual metadata keys used by V53."""
    fields = [
        "comfort_mode_now", "comfort_mode_soon", "num_occupants",
        "ahs_ahu_1_outside_air_temperature_sensor", "hws_supply_water_temperature_sensor",
        "VAV_1_zone_air_temperature_sensor", "VAV_2_zone_air_temperature_sensor",
    ]
    metadata = {
        "n_continuous_action": 9, "n_discrete_action": 2,
        "observation_field_names": fields, "temp_indices": [0],
        "pressure_indices": [1, 8], "recirculation_indices": [2], "water_indices": [7],
        "comfort_temp_window": [293.0, 297.0], "eco_temp_window": [288.0, 301.0],
        "morning_start_hour": 6, "evening_start_hour": 19,
        "ahu_zone_assignments": {"ahu_1": ["room_1", "room_2"]},
        "zone_action_indices": {
            "VAV_1": {"supply_air_damper_percentage_command": 3, "reheat_valve_percentage_command": 4},
            "VAV_2": {"supply_air_damper_percentage_command": 5, "reheat_valve_percentage_command": 6},
        },
        "observation_normalization_metadata": {},
    }
    spec = {"continuous_action": SimpleNamespace(shape=(9,)), "discrete_action": SimpleNamespace(shape=(2,))}
    return metadata, spec


class NotebookTests(unittest.TestCase):
    def test_exact_v53_prefix_and_reproducible_export(self):
        baseline = baseline_notebook()
        prefix = controller_cell(baseline)["source"]
        for version in LABELS:
            with self.subTest(version=version):
                path = notebook_path(version)
                self.assertEqual(path.read_bytes(), serialized(version).encode("utf-8"))
                artifact = json.loads(path.read_text(encoding="utf-8"))
                self.assertEqual(controller_cell(artifact)["source"][:len(prefix)], prefix)
                self.assertEqual(artifact["cells"][-1]["source"], baseline["cells"][-1]["source"])
                for c in artifact["cells"]:
                    if c["cell_type"] == "code":
                        ast.parse("".join(c["source"]))
                        self.assertEqual(c["outputs"], [])

    def test_fallback_entrypoint_and_contract(self):
        meta, spec = fixture()
        for version in LABELS:
            with self.subTest(version=version):
                a = load_candidate(53).TransferPolicy(meta, spec)
                b = load_candidate(version).TransferPolicy(meta, spec)
                # Unsupported/off windows must not change V53's actions.
                for row in ([0, 0, 0, 273, 335, 295, 295],
                            [1, 1, 4, 278, 349, 294.5, 294.7],
                            [1, 1, 4, 270, 345, 288, 290],
                            [1, 1, 4, 313, 343, 302, 307]):
                    obs = np.array(row, dtype=np.float32)
                    ref = validate_action(a.get_action(obs.copy()), spec)
                    got = validate_action(b.get_action(obs.copy()), spec)
                    for key in ref:
                        np.testing.assert_array_equal(got[key], ref[key])

    def test_paired_score_rejects_missing_seed_and_weights_scenarios_equally(self):
        rows = []
        for config, seed, delta in (("x", 1, -.02), ("x", 2, -.02), ("y", 1, .06)):
            for version, loss in ((53, .10), (60, .10 + delta)):
                rows.append(dict(config=config, seed=seed, steps=8640, version=version,
                                 loss=loss, comfort=0.0, energy=loss, carbon=0.0,
                                 config_sha256=config))
        got = paired_summary(rows)["60"]
        self.assertAlmostEqual(got["delta_vs_v53"]["loss"], .02)
        self.assertEqual(got["wins"], 2)
        with self.assertRaises(ValueError):
            paired_summary(rows[:-1])
        rows[-1]["config_sha256"] = "changed"
        with self.assertRaisesRegex(ValueError, "configuration mismatch"):
            paired_summary(rows)


if __name__ == "__main__":
    unittest.main()
