"""Build the standalone P17 Kaggle notebook with unchanged gateway invocation."""

import argparse
import inspect
import json
from pathlib import Path
from tempfile import TemporaryDirectory

from ..common.simulator import load_controller
from ..p10.export import export as export_parent
from .model import AdaptiveDepartures, AdaptiveThermalActor, AdaptiveZoneResponse


def export(output):
    if output.suffix != ".ipynb" or output.exists():
        raise ValueError("Choose a new .ipynb file")
    with TemporaryDirectory(dir=output.parent) as tmp:
        path = Path(tmp) / "p17.ipynb"
        export_parent(path)
        doc = json.loads(path.read_text(encoding="utf-8"))
        cell, = [c for c in doc["cells"] if "class TransferPolicy(" in "".join(c["source"])]
        parent, wrapper = "".join(cell["source"]).split("class TransferPolicy(P9Policy):")
        if wrapper.count("PredictiveActor(self.actor)") != 1:
            raise ValueError("Unexpected P10 wrapper")
        code = "\n\n".join((
            parent,
            inspect.getsource(AdaptiveZoneResponse),
            inspect.getsource(AdaptiveDepartures),
            inspect.getsource(AdaptiveThermalActor),
            "class TransferPolicy(P9Policy):"
            + wrapper.replace("PredictiveActor(self.actor)", "AdaptiveThermalActor(self.actor)"),
        ))
        cell["source"] = code.splitlines(keepends=True)
        doc["cells"][0]["source"] = ["# P17 · Adaptive thermal dynamics, glide-path recovery, and honest standby\n"]
        path.write_text(json.dumps(doc, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
        load_controller(23, path=path)
        path.replace(output)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    export(parser.parse_args().output)
