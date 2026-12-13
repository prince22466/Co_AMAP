"""Generate a standalone P11 notebook from P10's validated export."""

import argparse
import inspect
import json
from pathlib import Path
from tempfile import TemporaryDirectory

from ..common.simulator import load_controller
from ..p10.export import export as export_parent
from .model import TankActor


def export(output):
    if output.suffix != ".ipynb" or output.exists():
        raise ValueError("Choose a new .ipynb path")
    with TemporaryDirectory(dir=output.parent) as tmp:
        path = Path(tmp) / "p11.ipynb"
        export_parent(path)
        notebook = json.loads(path.read_text(encoding="utf-8"))
        cell, = [c for c in notebook["cells"] if "class TransferPolicy(" in "".join(c["source"])]
        parent, wrapper = "".join(cell["source"]).split("class TransferPolicy(P9Policy):")
        if wrapper.count("PredictiveActor(self.actor)") != 1:
            raise ValueError("Unexpected P10 wrapper")
        source = "\n\n".join((parent, inspect.getsource(TankActor),
                              "class TransferPolicy(P9Policy):" + wrapper.replace(
                                  "PredictiveActor(self.actor)", "TankActor(self.actor)")))
        cell["source"] = source.splitlines(keepends=True)
        notebook["cells"][0]["source"] = ["# P11 · Tank-aware zone control\n"]
        path.write_text(json.dumps(notebook, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
        load_controller(23, path=path)
        path.replace(output)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    export(parser.parse_args().output)
