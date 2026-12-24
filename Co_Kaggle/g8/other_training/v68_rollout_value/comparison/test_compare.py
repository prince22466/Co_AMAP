"""Run from the training directory: python -m unittest discover -s comparison -v."""
import copy
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np

from compare import (HERE, PROJECT, calibrate, choice_stats, compare, join_scores,
                     key, macro, signs)
from rollout_value import read_rows


class Tests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.rows = read_rows(PROJECT/"data/prospective/pairs.jsonl")

    def test_exact_join_and_feature_guard(self):
        # Synthetic score values solely test matching, not physical predictions.
        scores = [dict(r, score_incumbent=1., score_challenger=2.) for r in self.rows]
        joined = join_scores(self.rows, list(reversed(scores)))
        self.assertEqual([key(r) for r in joined], [key(r) for r in self.rows])
        with self.assertRaisesRegex(ValueError, "every data key"):
            join_scores(self.rows, scores[:-1])
        with self.assertRaisesRegex(ValueError, "duplicate"):
            join_scores(self.rows, scores+[scores[0]])
        bad = copy.deepcopy(scores)
        bad[0]["x"][0] += 1e-6
        with self.assertRaisesRegex(ValueError, "features differ"):
            join_scores(self.rows, bad)
        bad = copy.deepcopy(scores)
        bad[0]["score_incumbent"] = float("nan")
        with self.assertRaisesRegex(ValueError, "nonfinite"):
            join_scores(self.rows, bad)

    def test_case_weight_and_training_only_calibration(self):
        r = lambda c, d, y: dict(case=c, split="train", score_incumbent=1.,
                                 score_challenger=1.+d, adv_10=[y, 0., 0.])
        rows = [r("one", 1., 1.), r("one", 1., 1.), r("two", 1., 3.)]
        self.assertAlmostEqual(calibrate(rows, 10), 2.)
        self.assertEqual(calibrate([r("one", 1., -1.)], 10), 0.)
        rows[-1]["split"] = "holdout"
        with self.assertRaisesRegex(ValueError, "training rows only"):
            calibrate(rows, 10)
        self.assertEqual(float(macro(rows, [1., 1., 3.])), 2.)

    def test_regret_and_joint_are_distinct(self):
        rows = [dict(case="A"), dict(case="B"), dict(case="B")]
        y = np.array([[-.1, -.02, .01], [-.09, -.01, -.01], [.01, .01, 0.]])
        actual = choice_stats(rows, y, [True, False, True])
        self.assertEqual(actual["challengers_chosen"], 2)
        self.assertEqual(actual["total_loss_improvements"], 1)
        self.assertEqual(actual["total_loss_regressions"], 1)
        self.assertEqual(actual["discomfort_regressions"], 1)
        self.assertEqual(actual["joint_improvements"], 0)
        self.assertAlmostEqual(actual["macro_mean_regret_vs_unconstrained_two_action_oracle"], .0325)
        np.testing.assert_array_equal(signs([-1., 0., 1.]), [-1, 0, 1])

    @unittest.skipUnless((HERE/"original_scores.jsonl").exists(), "original replay not ready")
    def test_complete_replayed_comparison(self):
        with tempfile.TemporaryDirectory() as tmp:
            report = compare(PROJECT/"data/prospective/pairs.jsonl",
                             HERE/"original_scores.jsonl",
                             PROJECT/"results/prospective/model.json", Path(tmp)/"report.json")
            self.assertEqual((report["train_pairs"], report["holdout_pairs"]), (9, 8))
            self.assertEqual(set(report["horizons"]), {"10", "48", "opening"})
            opening = report["horizons"]["opening"]
            self.assertEqual(opening["true_material_joint_opportunities"], 0)
            self.assertEqual(opening["decisions"]["learned_existing_joint_gate"]["challengers_chosen"], 0)
            self.assertEqual(len(opening["paired_predictions"]), 8)
            self.assertEqual(report["promotion"], "not accepted")
            canonical = HERE/"report.json"
            if canonical.exists():
                stored = json.loads(canonical.read_text())
                self.assertEqual(stored["source_sha256"], report["source_sha256"])
                for h, row in stored["horizons"].items():
                    other = report["horizons"][h]
                    self.assertEqual(row["strict_three_way_sign_agreement"],
                                     other["strict_three_way_sign_agreement"])
                    for name, mae in row["total_advantage_mae"].items():
                        self.assertAlmostEqual(mae, other["total_advantage_mae"][name], places=12)


if __name__ == "__main__":
    unittest.main()
