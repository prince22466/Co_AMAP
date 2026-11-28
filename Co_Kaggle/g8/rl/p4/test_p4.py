import ast
from pathlib import Path
import unittest
from unittest.mock import Mock

import numpy as np

from .model import POLICIES, Residual, select_policy


class ResidualTests(unittest.TestCase):
    def test_p4_and_common_do_not_import_earlier_versions(self):
        root = Path(__file__).resolve().parent.parent
        legacy = {"p0", "p1", "p2", "p3"}
        for package in ("p4", "common"):
            for path in (root / package).glob("*.py"):
                if path.name.startswith("test_"):
                    continue
                for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
                    if isinstance(node, (ast.Import, ast.ImportFrom)):
                        modules = [entry.name for entry in node.names]
                        if isinstance(node, ast.ImportFrom):
                            modules.append(node.module or "")
                        for module in modules:
                            self.assertFalse(legacy.intersection(module.split(".")), str(path))

    def setUp(self):
        self.original = {
            "continuous_action": np.array([0.2, -0.95, 0.3, 0.5], dtype=np.float32),
            "discrete_action": np.array([1, 1, 0], dtype=np.int32),
        }
        self.base = Mock()
        self.base.ahus = [
            {"run": i, "supply": i, "zones": [i]} for i in range(3)
        ]

    def test_zero_is_exact_passthrough(self):
        self.assertIs(Residual(0.0).apply(self.base, None, self.original), self.original)
        self.base._read_zone.assert_not_called()

    def test_offset_clips_and_only_touches_running_supply(self):
        result = Residual(-1.0).apply(self.base, None, self.original)
        np.testing.assert_allclose(result["continuous_action"], [0.1, -1, 0.3, 0.5])
        np.testing.assert_allclose(self.original["continuous_action"], [0.2, -0.95, 0.3, 0.5])
        self.assertEqual(result["continuous_action"].dtype, np.float32)
        self.assertIs(result["discrete_action"], self.original["discrete_action"])

    def test_guard_checks_heating_and_missing_zones(self):
        self.base._read_zone.side_effect = [{"heating_error_k": 0.5}, {"heating_error_k": 0.51}]
        result = Residual(-1.0, 0.5).apply(self.base, None, self.original)
        np.testing.assert_allclose(result["continuous_action"], [0.1, -0.95, 0.3, 0.5])
        self.base._read_zone.side_effect = [None, None]
        result = Residual(-1.0, 0.5).apply(self.base, None, self.original)
        np.testing.assert_array_equal(result["continuous_action"], self.original["continuous_action"])

    def test_invalid_values(self):
        for offset in (float("nan"), 1, -2.1):
            with self.subTest(offset=offset), self.assertRaises(ValueError):
                Residual(offset)
        with self.assertRaises(ValueError):
            Residual(-1, -0.1)

    def test_policy_search_and_holdout_rejection(self):
        def make(scenario):
            return {p: [{"scenario": scenario, "steps": 864, "full_episode": False,
                         "mean_loss": 0.01 + abs(p.kelvin + 1.5) / 100.}]
                    for p in POLICIES}

        train = "building_train_4/phoenix_8"
        self.assertEqual(select_policy(make(train), [train])[0], Residual(-1.5))
        test = "building_train_8/phoenix_4"
        with self.assertRaisesRegex(ValueError, "training scenarios"):
            select_policy(make(test), [test])
        with self.assertRaisesRegex(ValueError, "Incomplete"):
            select_policy({}, [train])


if __name__ == "__main__":
    unittest.main()
