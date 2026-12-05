import json
import tempfile
import unittest
from pathlib import Path

from .benchmark import HERE, cases, default_data_root, notebook_policy, summarize


class TransferTests(unittest.TestCase):
    def test_panel_composition(self):
        with tempfile.TemporaryDirectory() as work:
            paths = cases(Path(work))
        self.assertEqual(len(paths), 22)
        self.assertEqual(len(set(paths)), len(paths))
        root = default_data_root() / "smart_buildings"
        old = {
            p.parent.name for p in (root / "training_scenarios").glob("*/*/config.gin")
        }
        manifest = json.loads((HERE / "cases.json").read_text())
        strips = [w for weather in manifest.values() for w in weather]
        self.assertEqual(len(set(strips)), 12)
        self.assertTrue(old.isdisjoint(strips))
        for strip in strips:
            self.assertTrue((root / "weather" / f"{strip}.yaml").is_file())

    def test_v34_entrypoint(self):
        self.assertEqual(notebook_policy(34).__name__, "ResidualPolicy")

    def test_anchor_preserves_local_differences(self):
        rows = [
            {"version": v, "scenario": s, "loss": loss}
            for v, losses in [(33, [0.02, 0.06]), (34, [0.01, 0.05])]
            for s, loss in zip(["building_train_5/test", "building_0500/test"], losses)
        ]
        summary = summarize(rows, {33: 0.03719, 34: 0.03735})
        self.assertAlmostEqual(summary["combined"][33]["raw"], 0.04)
        self.assertAlmostEqual(summary["combined"][34]["anchored"], 0.02719)
        self.assertAlmostEqual(summary["combined"][34]["anchored_error"], -0.01016)


if __name__ == "__main__":
    unittest.main()
