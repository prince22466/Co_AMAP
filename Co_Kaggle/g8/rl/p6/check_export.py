"""Replay a training trace and verify exact notebook/package action parity."""
import argparse
from pathlib import Path

import numpy as np

from ..common.simulator import default_data_root, load_controller
from ..p4.train import rollout
from ..p5.model import ResidualActor
from .model import ResponseActor
from .train import read_json


class CompareActions:
    def __init__(self, path, actor):
        self.policy_type = load_controller(23, path=path)
        self.actor = actor
        self.gateway = None
        self.changed_from_v23 = 0

    def apply(self, baseline, obs, nominal):
        if self.gateway is None:
            self.gateway = self.policy_type(baseline.building_meta_data, baseline.action_spec)
        reference = self.actor.apply(baseline, obs, nominal)
        actual = self.gateway.get_action(obs)
        for key in reference:
            np.testing.assert_array_equal(reference[key], actual[key], strict=True)
        self.changed_from_v23 += int(any(
            not np.array_equal(nominal[key], actual[key]) for key in nominal))
        return actual


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("notebook", type=Path)
    args = parser.parse_args()
    saved = read_json(args.checkpoint)
    actor = ResponseActor(ResidualActor(tuple(saved["weights"])), saved["response"])
    check = CompareActions(args.notebook.resolve(), actor)
    result = rollout((default_data_root(), "building_train_2/singapore_1", 432, 46, check))
    if not check.changed_from_v23:
        raise RuntimeError("The replay did not exercise active residual control")
    print(f"Matched {result['steps']} gateway actions, {check.changed_from_v23} differed from V23")
