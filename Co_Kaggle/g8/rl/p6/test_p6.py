"""Regression checks for the training split, checkpoint and gateway export."""
import tempfile
import unittest
from pathlib import Path

import numpy as np

from ..common.evaluation import mean_loss, split_scenarios
from ..common.simulator import default_data_root, discover_scenarios, load_controller
from .export import export
from .learning import fit_actor
from .train import PILOT, load_actor, read_json

RUN = Path(__file__).parent / "run1"


class P6Tests(unittest.TestCase):
    def test_checkpoint_matches_train_only_fit(self):
        groups = split_scenarios(discover_scenarios(default_data_root()))
        pilot, _, digest = load_actor(PILOT)
        saved = read_json(RUN / "best.json")
        self.assertEqual(saved["pilot_sha256"], digest)
        history = read_json(PILOT.parents[1] / "run1/history.json")
        fitted = fit_actor(pilot, history, set(groups["train"]))
        np.testing.assert_allclose(fitted.weights, saved["weights"], atol=1e-12, rtol=0)
        self.assertFalse(np.allclose(fitted.weights, pilot.weights))
        screen = read_json(RUN / "training.json")
        for group in screen["rows"]:
            self.assertTrue(all(row["scenario"] in groups["train"] for row in group))
        best = min(zip(screen["rows"], screen["responses"]), key=lambda item: mean_loss(item[0]))
        self.assertEqual(best[1], saved["response"])
        with self.assertRaisesRegex(ValueError, "Non-training"):
            fit_actor(pilot, history, set(groups["test"]))

    def test_export_matches_committed_submission(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "p6.ipynb"
            export(RUN / "best.json", path)
            released = PILOT.parents[4] / "submissions/submission-nb - Version 36.ipynb"
            self.assertEqual(read_json(path), read_json(released))
            load_controller(23, path=path)
