"""Export the released Version 38 controller plus the frozen P9 weights."""

import argparse
import inspect
import json
from pathlib import Path

from ..common.simulator import load_controller
from .checkpoint import load_policy
from .model import HeatingTimingActor


def export(checkpoint, output):
    weights = load_policy(checkpoint).weights
    released = Path(__file__).resolve().parents[2] / "submissions/submission-nb - Version 38.ipynb"
    notebook = json.loads(released.read_text(encoding="utf-8"))
    cell, = [cell for cell in notebook["cells"] if "class TransferPolicy(" in "".join(cell["source"])]
    source = "".join(cell["source"]).replace("class TransferPolicy(", "class P8Policy(", 1)
    wrapper = f"""
class TransferPolicy(P8Policy):
    def __init__(self, building_meta_data, action_spec):
        super().__init__(building_meta_data, action_spec)
        self.actor = HeatingTimingActor(self.actor, {weights!r})
"""
    source = "\n\n".join((source, "from collections import deque\nfrom dataclasses import replace",
                          inspect.getsource(HeatingTimingActor), wrapper))
    compile(source, str(output), "exec")
    cell["source"] = source.splitlines(keepends=True)
    notebook["cells"][0]["source"] = ["# P9 · learned HVAC residual policy over Version 38\n"]
    output.write_text(json.dumps(notebook, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    load_controller(23, path=output)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    export(args.checkpoint, args.output)
