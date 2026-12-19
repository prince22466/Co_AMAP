"""Small scoring checks that do not need simulator assets."""

import unittest

from .benchmark import summarize


class PairTests(unittest.TestCase):
    def setUp(self):
        self.ref = dict(
            scenario="building_a/climate_1", source="transfer", seed=1,
            simulator_seeds={"occupancy": 1, "convection": 2},
            steps=72, full_episode=False, mean_loss=0.02,
            loss_components=dict(comfort=0.01, energy=0.01, carbon=0.0),
        )
        self.new = dict(self.ref, mean_loss=0.01,
                        loss_components=dict(comfort=0.0, energy=0.01, carbon=0.0))
        self.pair = dict(p20=self.ref, p23=self.new)

    def test_loss_sign_and_wins(self):
        tie = dict(self.ref, scenario="building_b/climate_1")
        result = summarize([self.pair, dict(p20=tie, p23=tie)])
        self.assertAlmostEqual(result["delta"], -0.005)
        self.assertAlmostEqual(result["component_delta"]["comfort"], -0.005)
        self.assertEqual(result["wins"], 1)

    def test_reject_unpaired_runs(self):
        for change in (dict(seed=2), dict(simulator_seeds={}), dict(source="shipped"),
                       dict(scenario="other"), dict(steps=71)):
            with self.subTest(change=change), self.assertRaises(ValueError):
                summarize([dict(p20=self.ref, p23=dict(self.new, **change))])
        with self.assertRaises(ValueError):
            summarize([self.pair, self.pair])
