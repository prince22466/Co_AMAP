"""Compare the standalone notebook with the trained package on hot and cold traces."""

import argparse
from pathlib import Path

from ..common.simulator import default_data_root
from ..p4.train import rollout
from ..p5.train import read_json
from ..p6.check_export import CompareActions
from .checkpoint import load_p7

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("notebook", type=Path)
    args = parser.parse_args()
    actor = load_p7(read_json(args.checkpoint))
    for case in ("building_train_2/fairbanks_2", "building_train_7/singapore_6"):
        check = CompareActions(args.notebook.resolve(), actor)
        result = rollout((default_data_root(), case, 432, 42, check))
        if not check.changed_from_v23:
            raise RuntimeError(f"No active residual actions on {case}")
        print(f"{case}: {result['steps']} exact action matches", flush=True)
