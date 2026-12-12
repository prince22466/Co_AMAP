"""Build a self-contained P10 inference notebook from the pinned P9 policy."""

import argparse
import inspect
import json
from pathlib import Path
from tempfile import TemporaryDirectory

from ..common.simulator import load_controller
from ..p9.checkpoint import BEST
from ..p9.export import export as export_parent
from . import model
from .checkpoint import load_policy


def export(output):
    load_policy()  # Check the P9 and parent digests before publishing anything.
    if output.suffix != ".ipynb" or output.exists():
        raise ValueError("Choose a new .ipynb path")
    with TemporaryDirectory(dir=output.parent) as tmp:
        path = Path(tmp) / "p10.ipynb"
        export_parent(BEST, path)
        notebook = json.loads(path.read_text(encoding="utf-8"))
        cell, = [c for c in notebook["cells"] if "class TransferPolicy(" in "".join(c["source"])]
        parent = "".join(cell["source"]).replace("class TransferPolicy(", "class P9Policy(", 1)
        wrapper = """
class TransferPolicy(P9Policy):
    def __init__(self, building_meta_data, action_spec):
        super().__init__(building_meta_data, action_spec)
        self.actor = PredictiveActor(self.actor)
"""
        source = "\n\n".join((parent, inspect.getsource(model), wrapper))
        cell["source"] = source.splitlines(keepends=True)
        notebook["cells"][0]["source"] = ["# P10 · Predictive zone control\n"]
        path.write_text(json.dumps(notebook, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
        load_controller(23, path=path)
        path.replace(output)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    export(parser.parse_args().output)
