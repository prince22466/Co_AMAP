"""Check that learned targets preserve P8 outside their intended operating mode."""

import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

from ..p8.checkpoint import load_candidate
from ..p8.test_p8 import base
from . import experiment
from .checkpoint import ZERO
from .model import HeatingTimingActor


class HeatingTimingTests(unittest.TestCase):
    def setUp(self):
        self.p8 = load_candidate()
        self.baseline = base()

    def equal_to_p8(self, policy, obs, baseline=None):
        baseline = baseline or self.baseline
        expected = self.p8.apply(baseline, obs, {})
        actual = policy.apply(baseline, obs, {})
        for key in expected:
            np.testing.assert_array_equal(actual[key], expected[key])

    def test_zero_weights_reproduce_p8(self):
        policy = HeatingTimingActor(self.p8, ZERO)
        for obs in ([0, 0, 290, 291, 260], [0, 1, 295.2, 295.3, 260],
                    [1, 0, 290, 293, 260], [1, 0, 301, 302, 307]):
            for _ in range(5):
                self.equal_to_p8(policy, obs)

    def test_deeper_setback_respects_history_and_new_episode(self):
        policy = HeatingTimingActor(self.p8, (2.0, *ZERO[1:]))
        obs = [0, 0, 290, 291, 260]
        for _ in range(3):
            self.equal_to_p8(policy, obs)
        self.assertEqual(self.p8.apply(self.baseline, obs, {})["discrete_action"][0], 1)
        self.assertEqual(policy.apply(self.baseline, obs, {})["discrete_action"][0], 0)
        self.equal_to_p8(policy, obs, baseline=base())

    def test_preheat_adds_heat_and_preserves_mixed_loads(self):
        policy = HeatingTimingActor(self.p8, (*ZERO[:4], 0.6, *ZERO[5:]))
        obs = [0, 1, 295.2, 295.3, 260]
        for _ in range(3):
            self.equal_to_p8(policy, obs)
        self.assertEqual(self.p8.apply(self.baseline, obs, {})["discrete_action"][0], 0)
        self.assertEqual(policy.apply(self.baseline, obs, {})["discrete_action"][0], 1)
        self.equal_to_p8(policy, [0, 1, 295.2, 296.5, 260])
        self.equal_to_p8(policy, [1, 1, 295.2, 295.3, 260])

    def test_boiler_trim_only_changes_light_eco_heating(self):
        policy = HeatingTimingActor(self.p8, (*ZERO, 2.0, 0.0, 0.0, 0.0))
        light = [0, 0, 290.5, 291.3, 260]
        for _ in range(3):
            self.equal_to_p8(policy, light)
        action = policy.apply(self.baseline, light, {})
        baseline = self.p8.apply(self.baseline, light, {})
        supply = self.baseline.water_supply
        self.assertLess(action["continuous_action"][supply], baseline["continuous_action"][supply])
        self.equal_to_p8(policy, [0, 0, 284, 286, 260])
        self.equal_to_p8(policy, [0, 1, 290.5, 291.3, 260])

    def test_supply_reset_only_changes_light_warm_cooling(self):
        policy = HeatingTimingActor(self.p8, (*ZERO, 0., 0., 0., 0., 1., 0., 0., 0.))
        light = [1, 0, 296.5, 297.0, 305]
        supply = self.baseline.ahus[0]["supply"]
        commands = policy.apply(self.baseline, light, {})["continuous_action"]
        self.assertGreater(commands[supply], self.p8.apply(self.baseline, light, {})["continuous_action"][supply])
        self.equal_to_p8(policy, [1, 0, 301, 304, 305])
        self.equal_to_p8(policy, [1, 0, 289.0, 292.0, 260])


class PairedReplayTests(unittest.TestCase):
    def test_reuses_only_a_trajectory_with_identical_actions(self):
        weights = (1.0, *ZERO[1:])
        for identical in (True, False):
            baseline = {"comparison_actions_match": identical, "wall_seconds": 10.0, "mean_loss": 0.02}
            alternative = {"wall_seconds": 11.0, "mean_loss": 0.015}
            with self.subTest(identical=identical), patch.object(
                experiment, "run_episode", side_effect=[baseline, alternative]
            ) as rollout:
                p8, p9 = experiment.run_pair("root", "case", weights, 1728)
                self.assertEqual(p8["mean_loss"], 0.02)
                self.assertEqual(p9["reused"], identical)
                self.assertEqual(p9["mean_loss"], 0.02 if identical else 0.015)
                self.assertEqual(rollout.call_count, 1 if identical else 2)

    def test_baseline_fingerprint_survives_json_serialization(self):
        runtime = {"packages": [("numpy", "2.0.2")]}
        row = {"scenario": "building_train_1/fairbanks_1", "source": "shipped", "seed": 44,
               "steps": 1728, "full_episode": False, "terminated": False, "truncated": False,
               "mean_loss": 0.02, "loss_components": {"comfort": 0.01, "energy": 0.01, "carbon": 0.0}}
        with TemporaryDirectory() as tmp:
            path = Path(tmp)
            archived = path / "archived.json"
            archived.write_text(json.dumps({"panel": "expanded-prefix", "steps": 1728,
                                           "p8_sha256_lf": "p8", "runtime": runtime, "baseline": [row]}),
                                encoding="utf-8")
            args = SimpleNamespace(checkpoint=path / "best.json", panel="expanded-prefix",
                                   steps=1728, complete_episodes=False, reuse_baseline=archived,
                                   workers=1, max_concurrent_cells=100, out=path)
            entries = [(row["scenario"], row["source"], row["seed"], path / "config.gin")]
            with (patch.object(experiment, "load_policy", return_value=SimpleNamespace(weights=ZERO)),
                  patch.object(experiment, "runtime_fingerprint", return_value=runtime),
                  patch.object(experiment, "parent_digest", return_value="p8"),
                  patch.object(experiment, "paired_jobs", return_value=[(row, {**row, "reused": True})])):
                experiment.evaluate(args, None, path, entries)
            result = json.loads((path / "report.json").read_text(encoding="utf-8"))
            self.assertEqual(result["archived_p8_rows_used"], 1)


if __name__ == "__main__":
    unittest.main()
