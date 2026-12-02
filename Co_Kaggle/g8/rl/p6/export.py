"""Export the trained checkpoint in the standalone Version 35 gateway notebook."""
import argparse
import ast
import inspect
import json
from pathlib import Path

from ..p5.model import ResidualActor
from .model import ResponseActor
from .train import PILOT, load_actor, read_json


def export(checkpoint, output):
    saved = read_json(checkpoint)
    pilot, _, digest = load_actor(PILOT)
    if saved["pilot_sha256"] != digest:
        raise ValueError("P5 checkpoint changed")
    actor = ResponseActor(ResidualActor(tuple(saved["weights"])), saved["response"])
    path = PILOT.parents[4] / "submissions/submission-nb - Version 35.ipynb"
    nb = read_json(path)
    cell, = [c for c in nb["cells"] if "class TransferPolicy(" in "".join(c["source"])]
    source = "".join(cell["source"])
    start = source.index("PILOT_WEIGHTS = ")
    end = source.index("class TransferPolicy(", start)
    old_weights = ast.literal_eval(source[start:end].split("=", 1)[1].strip())
    if tuple(old_weights) != pilot.weights:
        raise ValueError("Version 35 does not embed the expected P5 pilot")
    source = (source[:start] + inspect.getsource(ResponseActor) +
              f"\n\nWEIGHTS = {actor.residual.weights!r}\nRESPONSE = {actor.response!r}\n\n" +
              source[end:])
    old = "ResidualActor(PILOT_WEIGHTS)"
    if source.count(old) != 1:
        raise ValueError("Unexpected gateway constructor")
    source = source.replace(old, "ResponseActor(ResidualActor(WEIGHTS), RESPONSE)")
    source = source.replace("Dispatch the frozen P5 pilot", "Dispatch the frozen P6 policy")
    compile(source, str(output), "exec")
    cell["source"] = source.splitlines(keepends=True)
    nb["cells"][0]["source"] = ["# P6 · Learned comfort response\n",
                                "Frozen policy for the Smart Buildings gateway.\n"]
    for entry in nb["cells"]:
        if entry["cell_type"] == "code":
            entry.update(outputs=[], execution_count=None)
    output.write_text(json.dumps(nb, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    export(args.checkpoint, args.output)
