"""Focused tests for the shared simulator helpers used by P4."""
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest

import numpy as np

from ..common.simulator import (
    discover_scenarios,
    simulator_working_directory,
    validate_action,
    weighted_losses,
)


class SimulatorTests(unittest.TestCase):
    def test_discovery_ignores_directories_named_config_gin(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            scenarios = root / "smart_buildings" / "training_scenarios"
            config = scenarios / "building_train_1" / "valid" / "config.gin"
            config.parent.mkdir(parents=True)
            config.touch()
            (scenarios / "building_train_1" / "not_a_file" / "config.gin").mkdir(parents=True)
            self.assertEqual(discover_scenarios(root), ["building_train_1/valid"])

    def test_working_directory_is_restored_on_error(self):
        before = Path.cwd()
        with TemporaryDirectory() as directory:
            with self.assertRaisesRegex(RuntimeError, "simulator failed"):
                with simulator_working_directory(Path(directory)):
                    self.assertEqual(Path.cwd(), Path(directory).resolve())
                    raise RuntimeError("simulator failed")
        self.assertEqual(Path.cwd(), before)

    def test_action_validation_does_not_repair_bad_commands(self):
        action = {
            "continuous_action": np.array([-1, 1], dtype=np.float32),
            "discrete_action": np.array([0, 1], dtype=np.int32),
        }
        spec = {key: SimpleNamespace(shape=value.shape) for key, value in action.items()}
        self.assertIs(validate_action(action, spec)["continuous_action"], action["continuous_action"])
        with self.assertRaises(ValueError):
            validate_action({**action, "continuous_action": np.array([0, np.nan], np.float32)}, spec)
        with self.assertRaises(TypeError):
            validate_action({**action, "discrete_action": np.array([0, 1], np.int64)}, spec)

    def test_weighted_losses_are_negative_reward(self):
        weights = {"productivity_weight": 6, "energy_cost_weight": 2, "carbon_emission_weight": 2}
        losses = weighted_losses(-0.1, 0.2, 0.3, weights)
        for key, expected in {"comfort": 0.06, "energy": 0.04, "carbon": 0.06}.items():
            self.assertAlmostEqual(losses[key], expected)
        self.assertAlmostEqual(sum(losses.values()), 0.16)
