"""Export P9 over the exact P8 notebook; no repository imports at inference."""
import argparse
import inspect
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from dataclasses import asdict
from ..common.simulator import load_controller
from ..p8.export import export as export_p8
from .checkpoint import BEST, P8, load_candidate
from .model import PlantActor, Settings


def export(checkpoint, output):
    checkpoint, output = Path(checkpoint).resolve(), Path(output).resolve()
    if output in (checkpoint, P8.resolve(), BEST.resolve()):
        raise ValueError("Notebook output must not overwrite a checkpoint")
    actor = load_candidate(checkpoint)
    with TemporaryDirectory() as tmp:
        parent = Path(tmp) / "p8.ipynb"
        export_p8(P8, parent)
        nb = json.loads(parent.read_text(encoding="utf-8"))
    cell, = [c for c in nb["cells"] if "class TransferPolicy(" in "".join(c["source"])]
    source = "".join(cell["source"]).replace("class TransferPolicy(", "class P8Policy(", 1)
    source += "\n\n" + inspect.getsource(Settings).replace("class Settings:", "class P9Settings:")
    source += "\n\n" + inspect.getsource(PlantActor).replace("settings: Settings = Settings()", "settings: P9Settings = P9Settings()")
    source += f"""

class TransferPolicy(P8Policy):
    def __init__(self, building_meta_data, action_spec):
        super().__init__(building_meta_data, action_spec)
        self.actor = PlantActor(self.actor, P9Settings(**{asdict(actor.settings)!r}))
"""
    compile(source, str(output), "exec")
    cell["source"] = source.splitlines(keepends=True)
    nb["cells"][0]["source"] = ["# P9 demand-weighted dispatch candidate (not certified)\n"]
    for c in nb["cells"]:
        if c["cell_type"] == "code":
            c.update(outputs=[], execution_count=None)
    # Verify before publishing the finished notebook.
    with TemporaryDirectory(dir=output.parent) as tmp:
        staged = Path(tmp) / "p9.ipynb"
        staged.write_text(json.dumps(nb, indent=1, ensure_ascii=False)+"\n", encoding="utf-8")
        load_controller(23,path=staged)
        staged.replace(output)


if __name__ == "__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("checkpoint",type=Path,default=BEST)
    p.add_argument("output",type=Path)
    args=p.parse_args()
    export(args.checkpoint,args.output)
