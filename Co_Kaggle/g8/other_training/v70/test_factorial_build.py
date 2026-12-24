"""Verify frozen source provenance and organizer adapter lifecycle without evaluating data."""
import json
from pathlib import Path
import tempfile
import unittest

from gateway_smoke import probe
from test_build import REPO, V68, load_through_gateway, example_metadata
from rebuild_factorial import HERE
from rebuild_factorial import frozen_arms, W, sha


class TestFactorialBuild(unittest.TestCase):
    def test_exact_frozen_notebooks(self):
        arts = frozen_arms(V68.read_bytes())
        for arm, name in (("equal3", "a1audit-equal3-1152"), ("equal3_hold", "a1audit-equal3_hold-1152")):
            measured = json.loads((W / "receipts_compact.json").read_bytes())[name]
            self.assertEqual(sha(arts[arm]), measured["notebook_sha"])

    def test_frozen_submission_matches_hold_only(self):
        submitted = HERE.parents[1] / "submissions" / "submission-nb - Version 70.ipynb"
        lock = json.loads((HERE / "freeze.json").read_bytes())
        self.assertEqual(sha(submitted.read_bytes()), lock["v70_sha256"])
        self.assertEqual(submitted.read_bytes(), frozen_arms(V68.read_bytes())["hold_only_frozen"])
        self.assertEqual(sha((HERE / "benchmark/panel.json").read_bytes()), lock["panel_sha256"])

    def test_actual_wrapper_order(self):
        artifacts = frozen_arms(V68.read_bytes())
        obj = load_through_gateway(json.loads(artifacts["equal3_hold"]))(example_metadata(), None)
        hold, inverse, native = type(obj.actor).__mro__[:3]
        self.assertIn("_water_supply_command", hold.__dict__)
        self.assertNotIn("dispatch", hold.__dict__)
        self.assertIn("dispatch", inverse.__dict__)
        self.assertNotIn("_water_supply_command", inverse.__dict__)
        self.assertTrue(callable(getattr(native, "dispatch", None)))
        self.assertTrue(callable(getattr(native, "_water_supply_command", None)))
        self.assertIsNot(hold._water_supply_command, native._water_supply_command)
        self.assertIsNot(inverse.dispatch, native.dispatch)

    def test_real_gateway_adapter(self):
        artifacts = frozen_arms(V68.read_bytes())
        with tempfile.TemporaryDirectory() as folder:
            for arm, b in artifacts.items():
                with self.subTest(arm=arm):
                    notebook = Path(folder) / (arm + ".ipynb")
                    notebook.write_bytes(b)
                    result = probe(notebook, REPO)
                    self.assertTrue(result["fresh_state"])
                    self.assertEqual(result["actions_checked"], 24)


if __name__ == "__main__":
    unittest.main()
