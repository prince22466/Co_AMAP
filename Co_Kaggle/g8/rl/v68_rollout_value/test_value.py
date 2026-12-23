"""Run: python -m unittest discover -s . -p 'test_value.py' -v"""
import copy
import json
import tempfile
import unittest
from pathlib import Path
import numpy as np
from rollout_value import design, estimate, fit, proposes, read_rows, validate
from train import HERE, offline_checks, train


class Tests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.rows = read_rows(HERE/"data/pairs.jsonl")
        cls.dev, cls.hold = validate(cls.rows)
        cls.model = fit(cls.dev)

    def test_archive_shape_and_keys(self):
        self.assertEqual((len(self.dev), len(self.hold)), (32, 32))
        self.assertEqual(len({r['case'] for r in self.rows}), 8)
        self.assertEqual(len({r['layout'] for r in self.rows}), 6)

    def test_split_isolation(self):
        for key in ["case", "layout", "weather"]:
            rows = copy.deepcopy(self.rows)
            rows[-1][key] = rows[0][key]
            with self.assertRaisesRegex(ValueError, "split leakage"):
                validate(rows)
        with self.assertRaisesRegex(ValueError, "duplicate"):
            validate(self.rows + [self.rows[0]])

    def test_explicit_known_layout_cases(self):
        rows = copy.deepcopy(self.rows)
        for r in rows:
            if r["case"] == "chold8a":
                r["layout"] = self.dev[0]["layout"]
        train_rows, held = validate(rows, known_layout_cases=["chold8a"])
        self.assertEqual(len(train_rows), 32)
        self.assertEqual(len(held), 32)

    def test_known_layout_wins_do_not_count_toward_unseen_transfer(self):
        ev = {"macro_mae_by_horizon": {"48": {
            "critic_mae": [0.01] * 3, "unchanged_mae": [0.02] * 3}},
            "shadow_vs_v68": {"proposed": 2, "actually_material_joint": 2,
                              "material_joint_layouts": ["known", "new1"]}}
        checks = offline_checks(ev, 48, {"known"})
        self.assertFalse(checks["benefit_on_at_least_two_unseen_layouts"])
        ev["shadow_vs_v68"]["material_joint_layouts"] = ["new1", "new2"]
        self.assertTrue(all(offline_checks(ev, 48, {"known"}).values()))

    def test_opening_head_needs_real_complete_labels(self):
        rows = copy.deepcopy(self.rows)
        for r in rows:
            r.update(adv_opening=[0.1, -0.02, 0.03], opening_tick=170, opening_n_steps=190)
        dev, _ = validate(rows)
        model = fit(dev)
        np.testing.assert_allclose(estimate(model, dev[0]["x"], dev[0]["incumbent"], "opening"),
                                   [0.1, -0.02, 0.03])
        dev[0].pop("adv_opening")
        self.assertNotIn("opening", fit(dev)["heads"])
        rows[-1]["opening_n_steps"] = 175
        with self.assertRaisesRegex(ValueError, "opening"):
            validate(rows)

    def test_training_rejects_holdout(self):
        with self.assertRaises(ValueError):
            fit(self.rows)
        perturbed = copy.deepcopy(self.rows)
        for r in perturbed:
            if r["split"] == "holdout":
                r["adv_48"] = [5., 8., 13.]
        self.assertEqual(fit(validate(perturbed)[0]), self.model)

    def test_outcome_not_an_input(self):
        a = self.dev[0]
        b = dict(a, adv_48=[9., -2., -4.], hot_steps_delta_48=300)
        np.testing.assert_array_equal(estimate(self.model,a['x'],a['incumbent']),
                                      estimate(self.model,b['x'],b['incumbent']))

    def test_abstain_on_unsafe_or_unsupported(self):
        args = (self.model, self.dev[0]['x'], "p10", "sat_296")
        self.assertFalse(proposes(*args, feasible=False, normal_cooling=True))
        self.assertFalse(proposes(*args, feasible=True, normal_cooling=False))
        self.assertFalse(proposes(self.model, [float("nan")]*7, "p10", "sat_296",
                                  feasible=True, normal_cooling=True))
        with self.assertRaises(ValueError):
            design([float("inf")]*7, "p10")
        with self.assertRaises(ValueError):
            estimate(self.model, self.dev[0]['x'], "p10", 720)

    def test_shadow_positive_control_requires_all_three_outcomes(self):
        # Synthetic decision-logic test only, never training data or performance.
        model = copy.deepcopy(self.model)
        x = [0., 0., 0., 0., 1., 1., 0.]
        model["support"] = [{"x":x, "grid":True, "layout":b}
                            for b in ("A","A","B")]
        model["heads"]["48"]["coef"] = np.zeros((8,3)).tolist()
        model["heads"]["48"]["offset"] = [-0.002, -0.001, 0.0]
        def vote():
            return proposes(model, x, "sat_291", "sat_293",
                            feasible=True, normal_cooling=True)
        self.assertTrue(vote())
        model["heads"]["48"]["offset"][2] = 0.00001
        self.assertFalse(vote())
        model["heads"]["48"]["offset"] = [-1e-5, -1e-5, 0.]
        self.assertFalse(vote())

    def test_serialize_predict_and_report(self):
        with tempfile.TemporaryDirectory() as tmp:
            result = train(HERE/"data/pairs.jsonl", Path(tmp))
            model = json.loads((Path(tmp)/"model.json").read_text())
            self.assertEqual(model, self.model)
            x, inc = self.dev[0]['x'], self.dev[0]['incumbent']
            for h in (10,48):
                y = estimate(model,x,inc,h)
                self.assertEqual(y.shape,(3,))
                self.assertTrue(np.all(np.isfinite(y)))
            self.assertEqual(result["acceptance"]["promotion"], "not accepted")
            self.assertEqual(result["shadow_vs_v68"]["available_material_joint"],0)


if __name__ == "__main__":
    unittest.main()
