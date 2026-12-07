"""Export the exact P8 candidate as a standalone gateway notebook."""
import argparse
import inspect
import json
from pathlib import Path

from ..common.simulator import load_controller
from .checkpoint import BEST, load_saved_candidate
from .model import LoadActor, Settings


def export(checkpoint, output):
    saved = json.loads(Path(checkpoint).read_text(encoding="utf-8"))
    actor = load_saved_candidate(saved)
    # Reuse the released P7 exporter to verify all parent dependencies and
    # embed precisely the P7 checkpoint referenced by P8.
    from ..p7.export import export as export_p7
    from tempfile import TemporaryDirectory
    with TemporaryDirectory() as tmp:
        parent = Path(tmp) / "p7.ipynb"
        parent_checkpoint = Path(tmp) / "p7.json"
        parent_checkpoint.write_text(json.dumps(saved["p7"]), encoding="utf-8")
        export_p7(parent_checkpoint, parent)
        nb = json.loads(parent.read_text(encoding="utf-8"))
    cell, = [c for c in nb["cells"] if "class TransferPolicy(" in "".join(c["source"])]
    source = "".join(cell["source"]).replace("class TransferPolicy(", "class P7Policy(", 1)
    wrapper = f"""
class TransferPolicy(P7Policy):
    def __init__(self, building_meta_data, action_spec):
        super().__init__(building_meta_data, action_spec)
        self.actor = LoadActor(self.actor, Settings(**{saved['settings']!r}),
                               {actor.cold_enabled!r}, {actor.warm_enabled!r})
"""
    source += "\n\n" + inspect.getsource(Settings) + "\n\n" + inspect.getsource(LoadActor) + "\n\n" + wrapper
    compile(source, str(output), "exec")
    cell["source"] = source.splitlines(keepends=True)
    nb["cells"][0]["source"] = ["# Version 38 · P8 load-adaptive dispatch candidate\n"]
    for c in nb["cells"]:
        if c["cell_type"] == "code":
            c.update(outputs=[], execution_count=None)
    Path(output).write_text(json.dumps(nb, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    load_controller(23, path=Path(output))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("checkpoint", type=Path, default=BEST)
    p.add_argument("output", type=Path)
    args = p.parse_args()
    export(args.checkpoint, args.output)
