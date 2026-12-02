"""Regression checks for the training split, checkpoint and gateway export."""
import hashlib
import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

from ..common.evaluation import mean_loss, split_scenarios
from ..common.simulator import default_data_root, discover_scenarios, load_controller
from .export import export
from .learning import fit_actor
from ..p5.train import read_json
from .checkpoint import G8, P5_RUNS, PILOT, load_checkpoint, load_pilot
from .train import score, train

RUN = Path(__file__).parent / "run1"


class P6Tests(unittest.TestCase):
    def test_checkpoint_matches_train_only_fit(self):
        groups = split_scenarios(discover_scenarios(default_data_root()))
        pilot, digest, _ = load_pilot()
        saved = read_json(RUN / "best.json")
        self.assertEqual(saved["pilot_sha256"], digest)
        history = read_json(P5_RUNS / "run1/history.json")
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

    def test_pilot_fingerprint_survives_windows_checkout(self):
        with tempfile.TemporaryDirectory() as tmp:
            pilot = Path(tmp) / "pilot.json"
            checkpoint = Path(tmp) / "checkpoint.json"
            crlf = PILOT.read_bytes().replace(b"\r\n", b"\n").replace(b"\n", b"\r\n")
            pilot.write_bytes(crlf)
            saved = read_json(RUN / "best.json")
            for digest in (saved["pilot_sha256"], hashlib.sha256(crlf).hexdigest()):
                checkpoint.write_text(json.dumps(dict(saved, pilot_sha256=digest)))
                _, actor, _ = load_checkpoint(checkpoint, pilot_path=pilot)
                self.assertEqual(actor.response, saved["response"])
            pilot.write_bytes(crlf.replace(b'"update": 1', b'"update": 2'))
            with self.assertRaisesRegex(ValueError, "P5 checkpoint changed"):
                load_checkpoint(checkpoint, pilot_path=pilot)

    def test_retraining_preserves_existing_run(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp)
            (out / "best.json").write_text("existing winner")
            with self.assertRaises(FileExistsError):
                train(None, None, [], 432, out)
            self.assertEqual((out / "best.json").read_text(), "existing winner")

    def test_published_scores_match_frozen_checkpoint_and_split(self):
        groups = split_scenarios(discover_scenarios(default_data_root()))
        saved = read_json(RUN / "best.json")
        for split, horizon in (("validation", 864), ("test", 864), ("test", "full")):
            with self.subTest(split=split, horizon=horizon):
                report = read_json(RUN / f"{split}_{horizon}.json")
                self.assertEqual(report, score(report["baseline"], report["rl"], saved))
                for rows in (report["baseline"], report["rl"]):
                    self.assertEqual([row["scenario"] for row in rows], groups[split])
                    for row in rows:
                        self.assertEqual(row["steps"], 8641 if horizon == "full" else horizon)
                        self.assertEqual(row["terminated"], horizon == "full")
                        self.assertAlmostEqual(sum(row["loss_components"].values()),
                                               row["mean_loss"], places=8)

    def test_export_matches_committed_submission(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "p6.ipynb"
            export(RUN / "best.json", path)
            released = G8 / "submissions/submission-nb - Version 36.ipynb"
            self.assertEqual(read_json(path), read_json(released))
            load_controller(23, path=path)
