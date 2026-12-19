"""P24 donor-bank and offline split contracts (no simulator required)."""

from dataclasses import asdict
from types import SimpleNamespace
import unittest

import numpy as np

from .fit_prior import aggregate, donor_cases
from .prior import DonorBank, fingerprint


def building(rows=8, cols=8):
    grid = np.zeros((rows, cols), dtype=np.uint8)
    grid[0] = grid[-1] = grid[:, 0] = grid[:, -1] = 1
    return SimpleNamespace(building_meta_data={"zone_map": grid, "num_floors": 1}, ahus=[{}])


def record(name, base, zones, ua=0.005):
    return {
        "building": name,
        **asdict(fingerprint(base, zones)),
        "parameters": {"gain_ratio": 1.3, "memory": 0.63, "ua_env": ua, "slab_coupling": 0.05},
        "model_weights": [0.1, 0.2, 0.3, 0.4],
        "samples": 64,
    }


class PriorTest(unittest.TestCase):
    def setUp(self):
        self.target, self.zones = building(), [{}] * 4
        self.gain = np.array([0.3, 0.4, 0.5, 0.6])
        self.similar = record("near", building(8, 9), self.zones)
        self.bank = DonorBank({"schema_version": 1, "donors": [self.similar]})

    def test_selects_neighbor_and_preserves_zone_gain_scaling(self):
        prior = self.bank.initial_estimate(self.target, self.zones, self.gain)
        self.assertEqual(prior.neighbors, ("near",))
        self.assertGreater(prior.strength, 0)
        self.assertLessEqual(prior.strength, 0.5)
        self.assertGreater(prior.ua_env, 0.0015)
        self.assertLess(prior.ua_env, self.similar["parameters"]["ua_env"])
        self.assertAlmostEqual(float(prior.model_weights.sum()), 1)
        np.testing.assert_allclose(prior.gain / self.gain, 1 + 0.3 * prior.strength)

    def test_no_same_plan_even_without_name_or_with_different_dtype(self):
        duplicate = record("alias", building(), self.zones)
        bank = DonorBank({"schema_version": 1, "donors": [duplicate, self.similar]})
        self.target.building_meta_data["zone_map"] = self.target.building_meta_data["zone_map"].astype(float)
        prior = bank.initial_estimate(self.target, self.zones, self.gain)
        self.assertEqual(prior.neighbors, ("near",))
        self.assertIsNone(bank.initial_estimate(self.target, self.zones, self.gain,
                                                exclude_buildings={"near"}))

    def test_missing_corrupt_and_out_of_distribution_map(self):
        for bad in [None, [["not a layout"]], np.ones((5, 8)), [[0, 3], [0, 1]]]:
            with self.subTest(bad=bad):
                self.target.building_meta_data["zone_map"] = bad
                self.assertIsNone(self.bank.initial_estimate(self.target, self.zones, self.gain))
        self.assertIsNone(self.bank.initial_estimate(building(500, 300), self.zones, self.gain))

    def test_low_evidence_receives_less_weight(self):
        high = self.bank.initial_estimate(self.target, self.zones, self.gain)
        bank = DonorBank({"schema_version": 1, "donors": [dict(self.similar, samples=4)]})
        low = bank.initial_estimate(self.target, self.zones, self.gain)
        self.assertLess(low.strength, high.strength)

    def test_fitting_excludes_heldout_groups_and_aggregates_buildings(self):
        rows = [{"scenario": f"building_train_{i}/weather", "source": "shipped"} for i in [1, 5, 8]]
        rows.append({"scenario": "building_0500/weather", "source": "transfer"})
        self.assertEqual(donor_cases(rows, [rows[0]["scenario"]]), [rows[0]])
        for row in rows[1:]:
            with self.assertRaises(ValueError):
                donor_cases(rows, [row["scenario"]])
        r0 = dict(self.similar, scenario="near/cold")
        r1 = dict(self.similar, scenario="near/hot",
                  parameters=dict(self.similar["parameters"], ua_env=0.003))
        collective, = aggregate([r0, r1])
        self.assertEqual(collective["cases"], ["near/cold", "near/hot"])
        self.assertAlmostEqual(collective["parameters"]["ua_env"], 0.004)
        with self.assertRaises(ValueError):
            DonorBank({"schema_version": 1, "donors": [r0, dict(r1, building="alias")]})


if __name__ == "__main__":
    unittest.main()
