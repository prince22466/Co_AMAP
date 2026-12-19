"""Check the frozen P23 protocol and per-panel criteria without simulator assets."""

import unittest
from pathlib import Path

from .comfort_benchmark import evaluate, protocol, report, summarize


def row(case, model, comfort, energy=0.25, carbon=0.125):
    return dict(case, model=model, full_episode=False, terminated=False, truncated=False,
                mean_loss=comfort + energy + carbon,
                loss_components=dict(comfort=comfort, energy=energy, carbon=carbon))


class ComfortTests(unittest.TestCase):
    def setUp(self):
        self.panels = {
            name: [{"before": row(case, "before", 0.25),
                    "after": row(case, "after", 0.125 if name == "development" else 0.0)}
                   for case in cases]
            for name, cases in protocol().items()
        }

    def test_equal_case_weight_despite_different_horizons(self):
        result = report(self.panels)
        self.assertTrue(result["passed"])
        self.assertEqual(result["overall"]["cases"], 8)
        self.assertEqual(result["overall"]["after_components"]["comfort"], 0.0625)
        self.assertEqual(result["overall"]["component_delta"]["comfort"], -0.1875)

    def test_comfort_must_improve_and_costs_cannot_offset_each_other(self):
        pair = self.panels["transfer"][0]
        for comfort, energy, carbon in ((0.25, 0, 0), (0, 0.251, 0), (0, 0, 0.126)):
            with self.subTest(comfort=comfort, energy=energy, carbon=carbon):
                pair["after"] = row(pair["before"], "after", comfort, energy, carbon)
                self.assertFalse(summarize([pair])["passed"])

    def test_overall_improvement_cannot_hide_a_panel_tie(self):
        for pair in self.panels["transfer"]:
            pair["after"] = dict(pair["before"], model="after")
        result = report(self.panels)
        self.assertTrue(result["overall"]["passed"])
        self.assertFalse(result["passed"])

    def test_both_policies_must_use_recorded_cases_and_seeds(self):
        for row_data in self.panels["transfer"][0].values():
            row_data["simulator_seeds"] = {"occupancy": 1, "convection": 2}
        with self.assertRaises(ValueError):
            report(self.panels)
        self.panels["transfer"].pop(0)
        with self.assertRaises(ValueError):
            report(self.panels)

    def test_wrong_baseline_rejected_before_rollout(self):
        with self.assertRaisesRegex(ValueError, "Expected .*model.py"):
            evaluate(Path(__file__), Path.cwd(), workers=1)

    def test_seed_override_is_checked_for_both_policies(self):
        for pairs in self.panels.values():
            for pair in pairs:
                for r in pair.values():
                    r["simulator_seeds"] = {"occupancy": 42, "convection": 43}
        self.assertTrue(report(self.panels, 42)["passed"])
        with self.assertRaises(ValueError):
            report(self.panels, 43)
