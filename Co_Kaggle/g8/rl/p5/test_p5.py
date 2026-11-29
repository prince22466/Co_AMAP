import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import numpy as np

from ..common.evaluation import split_scenarios
from ..common.simulator import default_data_root, discover_scenarios
from ..p4.train_ahu import unpack
from .learning import policy_step, sample_directions, scenario_batch
from .model import ANCHOR, ResidualActor, SIZE, context
from .train import REFERENCES, load_actor, output_writer, score, train


class TestP5(unittest.TestCase):
    def test_actor_initialization_and_bounded_heads(self):
        frozen = json.loads((REFERENCES / "best.json").read_bytes())
        self.assertEqual(ANCHOR, unpack(frozen["policy"]))
        x = np.ones(SIZE // 2)
        self.assertEqual(ResidualActor().settings(x), ANCHOR)
        for sign in (1, -1):
            policy = ResidualActor((sign * 100.,) * SIZE)
            settings = policy.settings(x)
            self.assertLessEqual(0, settings.margin)
            self.assertLessEqual(settings.margin, .9)
            self.assertLessEqual(0, settings.base)
            self.assertLessEqual(settings.high, 6)
            self.assertNotEqual(settings, ANCHOR)
        with self.assertRaises(ValueError):
            ResidualActor((float("nan"),) * SIZE)

    def test_shipped_checkpoint_matches_paired_training_and_validation(self):
        directory = Path(__file__).parent / "results" / "pilot"
        actor, saved, _ = load_actor(directory / "best.json")
        pilot = json.loads((directory / "pilot.json").read_bytes())
        cases = pilot["train"]
        rng = np.random.default_rng([pilot["seed"], pilot["update"], 5])
        np.testing.assert_array_equal(rng.integers(0, 2**31, size=len(cases)),
                                      [row["seed"] for row in cases])
        directions = sample_directions(rng, pilot["directions"])
        np.testing.assert_allclose(directions[0], pilot["direction"], atol=1e-12)
        plus, minus = (np.array([[row[sign]["mean_loss"] for row in cases]])
                       for sign in ("plus", "minus"))
        weights = policy_step(np.zeros(SIZE), directions, plus, minus,
                              pilot["sigma"], pilot["learning_rate"])
        np.testing.assert_allclose(weights, actor.weights, atol=1e-12)
        np.testing.assert_array_equal(actor.weights, pilot["candidate_weights"])
        archive = json.loads((REFERENCES / "evaluation_validation_864steps.json").read_bytes())
        baseline = archive["rl"]
        candidate = pilot["candidate_validation"]
        self.assertEqual([r["scenario"] for r in candidate], [r["scenario"] for r in baseline])
        mean = np.mean([r["mean_loss"] for r in candidate])
        self.assertAlmostEqual(saved["validation_loss"], mean)
        self.assertAlmostEqual(pilot["selected_reduction_vs_p3"],
                               1 - mean / archive["paired_p3"]["baseline_loss"])
        self.assertAlmostEqual(pilot["selected_delta_vs_p4"], mean - archive["rl_loss"])

    def test_output_writer_excludes_competitor_and_recovers_after_process_exit(self):
        with TemporaryDirectory() as directory:
            history = Path(directory) / "history.json"
            script = ("import os, sys; from pathlib import Path; "
                      "from Co_Kaggle.g8.rl.p5.train import output_writer; "
                      "guard = output_writer(Path(sys.argv[1])); "
                      "guard.__enter__(); os._exit(0)")
            command = [sys.executable, "-c", script, str(history)]
            with output_writer(history):
                rejected = subprocess.run(command, capture_output=True, text=True)
                self.assertNotEqual(rejected.returncode, 0)
                self.assertIn("Another P5 process", rejected.stderr)
                with output_writer(history.with_name("evaluation_test.json")):
                    pass
            subprocess.run(command, check=True)
            with output_writer(history):
                pass

    def test_features_use_available_sensors_and_schedule(self):
        base = Mock()
        base.ahus = [{"outdoor": 0, "zones": ["bad", "ok"]}]
        base.fields = {"comfort_mode_now": 1, "comfort_mode_soon": 2}
        base._value.side_effect = lambda obs, idx: obs[idx]
        base._outdoor_temperature.return_value = 308
        base._read_zone.side_effect = lambda _, z, f: (
            {"cooling_error_k": 6, "heating_error_k": 0} if z == "ok" else None)
        features = context(base, [0, 0, 1])
        np.testing.assert_allclose(features, [1, 1, 1, 0, 0, 1])
        base._schedule_fallback.return_value = base.comfort
        base._read_zone.side_effect = lambda *args: None
        base._outdoor_temperature.return_value = float("nan")
        np.testing.assert_allclose(context(base, [0, float("nan"), 1]), [1, 0, 0, 0, 1, 0])
        actor = ResidualActor((0., 1., 0., 0., 0., 0.) + (0.,) * 6)
        self.assertGreater(actor.settings(features).margin,
                           actor.settings([1, -1, 1, 0, 0, 1]).margin)

    def test_cycle_covers_all_twenty_cases(self):
        groups = split_scenarios(discover_scenarios(default_data_root()))
        for start in (1, 6):
            seen = []
            for i in range(start, start + 5):
                batch = scenario_batch(groups["train"], i, 42)
                self.assertEqual(len({s.split("/")[0] for s in batch}), 4)
                self.assertEqual(len({s.split("/")[1].rsplit("_", 1)[0] for s in batch}), 4)
                seen.extend(batch)
            self.assertCountEqual(seen, groups["train"])

    def test_gradient_moves_downhill_and_flat_returns_do_nothing(self):
        rng = np.random.default_rng(4)
        theta = rng.normal(size=SIZE)
        directions = sample_directions(rng, SIZE)
        np.testing.assert_allclose(directions @ directions.T, np.eye(SIZE) * SIZE, atol=1e-12)
        sigma = .2
        plus = ((theta + sigma * directions) ** 2).sum(axis=1)[:, None] + [0., 10.]
        minus = ((theta - sigma * directions) ** 2).sum(axis=1)[:, None] + [0., 10.]
        after = policy_step(theta, directions, plus, minus, sigma, .1)
        self.assertLess(np.linalg.norm(after), np.linalg.norm(theta))
        np.testing.assert_array_equal(policy_step(theta, directions, plus, plus, sigma, .1), theta)

    def test_paired_reference_and_incomparable_runs(self):
        archive = json.loads((REFERENCES / "evaluation_validation_864steps.json").read_bytes())
        rows = archive["rl"]
        report = score("validation", rows, rows)
        self.assertAlmostEqual(report["vs_p3"]["baseline_loss"], .013599536612301644)
        self.assertTrue(report["meets_15_percent"])
        self.assertFalse(report["below_001"])
        with self.assertRaises(ValueError):
            score("validation", rows[::-1], rows)
        changed = [{**r, "loss_components": {**r["loss_components"], "comfort": 0.}} for r in rows]
        with self.assertRaisesRegex(ValueError, "reference mismatch"):
            score("validation", changed, changed)
        changed_total = [{**r, "mean_loss": r["mean_loss"] + .001} for r in rows]
        with self.assertRaisesRegex(ValueError, "reference mismatch.*mean_loss"):
            score("validation", changed_total, changed_total)
        short = [{**r, "steps": 8} for r in rows]
        self.assertNotIn("vs_p3", score("validation", short, short))

    def test_promoted_checkpoint_matches_replayed_policy(self):
        groups = split_scenarios(discover_scenarios(default_data_root()))

        def fake_rollout(task):
            _, case, steps, _, actor = task
            return dict(scenario=case, steps=steps, full_episode=False,
                        mean_loss=1. + actor.weights[0])

        with TemporaryDirectory() as directory, patch("Co_Kaggle.g8.rl.p5.train.rollout", fake_rollout):
            root = Path(directory)
            args = SimpleNamespace(directions=2, seed=5, sigma=.2, learning_rate=.1,
                                   train_steps=16, eval_steps=8, validate_every=2,
                                   resume=False, init_checkpoint=None, out=root, updates=1)
            train(args, None, root, groups)
            saved = json.loads((root / "best.json").read_bytes())
            self.assertEqual(saved["update"], 1)
            replay = fake_rollout((root, groups["validation"][0], 8, 42,
                                   ResidualActor(tuple(saved["weights"]))))
            self.assertAlmostEqual(saved["validation_loss"], replay["mean_loss"])
            # A new run evaluates the supplied weights before using them.
            args.init_checkpoint = root / "best.json"
            args.out = root / "warm"
            args.out.mkdir()
            train(args, None, root, groups)
            warm = json.loads((args.out / "history.json").read_bytes())
            self.assertIsNotNone(warm["init_checkpoint_sha256"])
            self.assertLessEqual(warm["best"]["validation_loss"], saved["validation_loss"])
            self.assertNotEqual(warm["current_weights"], saved["weights"])

    def test_training_resume_and_fallback(self):
        groups = split_scenarios(discover_scenarios(default_data_root()))

        def fake_rollout(task):
            _, name, steps, _, actor = task
            self.assertNotIn(name, groups["test"])
            # Training rewards favor nonzero weights; validation favors the anchor.
            delta = actor.weights[0] if name in groups["train"] else np.linalg.norm(actor.weights)
            return dict(scenario=name, steps=steps, full_episode=False, mean_loss=1. + delta)

        with TemporaryDirectory() as directory, patch("Co_Kaggle.g8.rl.p5.train.rollout", fake_rollout):
            options = dict(directions=2, seed=5, sigma=.2, learning_rate=.1, train_steps=16,
                           eval_steps=8, validate_every=1, resume=False, init_checkpoint=None)
            root = Path(directory)
            args = SimpleNamespace(**options, out=root, updates=1)
            train(args, None, root, groups)
            args.resume, args.updates = True, 2
            train(args, None, root, groups)
            saved = json.loads((root / "history.json").read_bytes())
            self.assertEqual(saved["best"]["update"], 0)
            self.assertGreater(np.linalg.norm(saved["current_weights"]), 0.)
            self.assertEqual(saved["best"], json.loads((root / "best.json").read_bytes()))
            args.out, args.resume = root / "fresh", False
            args.out.mkdir()
            train(args, None, root, groups)
            self.assertEqual(saved, json.loads((args.out / "history.json").read_bytes()))


if __name__ == "__main__":
    unittest.main()
