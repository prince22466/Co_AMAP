"""Export a standalone P7 notebook with the exact P6 parent used in training."""

import argparse
import inspect
import json
from pathlib import Path
from tempfile import TemporaryDirectory

from ..p5.train import read_json
from ..p6.export import export as export_p6
from .checkpoint import P6, load_p7
from .dispatch import WeatherActor
from .model import ZoneActor


def export(checkpoint, output):
    saved = read_json(checkpoint)
    load_p7(saved)
    with TemporaryDirectory() as tmp:
        parent_path = Path(tmp) / "p6.ipynb"
        export_p6(P6, parent_path)
        notebook = read_json(parent_path)
    (cell,) = [c for c in notebook["cells"] if "class TransferPolicy(" in "".join(c["source"])]
    source = "".join(cell["source"])
    start = source.index("class TransferPolicy(")
    parent = source[start:].replace("class TransferPolicy(", "class P6Policy(", 1)
    wrapper = f"""
class TransferPolicy(P6Policy):
    def __init__(self, building_meta_data, action_spec):
        super().__init__(building_meta_data, action_spec)
        self.actor = WeatherActor(self.actor, ZoneActor(**{saved["zone"]!r}), **{saved["weather"]!r})
"""
    source = "\n\n".join(
        [
            source[:start],
            parent,
            inspect.getsource(ZoneActor),
            inspect.getsource(WeatherActor),
            wrapper,
        ]
    )
    compile(source, str(output), "exec")
    cell["source"] = source.splitlines(keepends=True)
    notebook["cells"][0]["source"] = ["# Version 37 · P7 weather-dependent airflow policy\n"]
    output.write_text(json.dumps(notebook, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    export(args.checkpoint, args.output)
