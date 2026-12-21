"""Assemble and load candidate notebooks without invoking Kaggle's gateway."""
from __future__ import annotations

import ast
import copy
import hashlib
import json
from pathlib import Path
import sys
from types import ModuleType, SimpleNamespace

HERE = Path(__file__).resolve().parent
SUBMISSIONS = HERE.parents[1] / "submissions"
V53_SHA256 = "ccdb075f0fa235df2358b84a0bbdef2d82305652ee8290d1cd357983077eea41"
GATEWAY_IMPORT = "from kaggle_evaluation import smart_buildings_inference_server"
LABELS = {
    60: "V53 + same-service HVAC allocation",
    61: "V53 + guarded arrival heating allocation",
    62: "V53 + tank-aware ranking for occupied heating",
}


def notebook_path(version):
    if version not in (53, *LABELS):
        raise ValueError(f"Unknown notebook version: {version}")
    return SUBMISSIONS / f"submission-nb - Version {version}.ipynb"


def baseline_notebook():
    raw = notebook_path(53).read_bytes()
    if hashlib.sha256(raw).hexdigest() != V53_SHA256:
        raise ValueError("The V53 baseline changed; review and deliberately repin it before reuse")
    return json.loads(raw)


def controller_cell(notebook):
    cells = [
        c for c in notebook["cells"]
        if c["cell_type"] == "code" and "class TransferPolicy(" in "".join(c["source"])
    ]
    if len(cells) != 1:
        raise ValueError("Expected one controller cell")
    return cells[0]


def validate_overlay(overlay):
    tree = ast.parse(overlay)
    if sum(isinstance(node, ast.ClassDef) and node.name == "TransferPolicy" for node in tree.body) != 1:
        raise ValueError("An overlay must define exactly one TransferPolicy")


def assemble(version):
    baseline = baseline_notebook()
    if version == 53:
        return baseline
    notebook = copy.deepcopy(baseline)
    cell = controller_cell(notebook)
    overlay = (HERE / f"v{version}.py").read_text(encoding="utf-8").strip() + "\n"
    validate_overlay(overlay)
    cell["source"] = [*cell["source"], "\n", "\n", *overlay.splitlines(keepends=True)]
    notebook["cells"][0]["source"] = [
        f"# Version {version}: {LABELS[version]}\n",
        "\n",
        "Experimental candidate. No Kaggle or full-episode performance claim.\n",
    ]
    for current, purpose in zip(notebook["cells"], ("overview", "policy", "gateway")):
        current["id"] = f"v{version}-{purpose}"
        if current["cell_type"] == "code":
            current["outputs"] = []
            current["execution_count"] = None
    return notebook


def serialized(version):
    return json.dumps(assemble(version), ensure_ascii=False, indent=1) + "\n"


class LocalPolicy:
    def __init__(self, building_meta_data, action_spec):
        self.building_meta_data = building_meta_data
        self.action_spec = action_spec


def load_candidate(version):
    """Run the exact checked-in controller cell, skipping only the Kaggle import."""
    path = notebook_path(version)
    if version == 53:
        notebook = baseline_notebook()
    elif path.is_file():
        notebook = json.loads(path.read_text(encoding="utf-8"))
    else:
        notebook = assemble(version)
    source = "".join(controller_cell(notebook)["source"])
    if source.count(GATEWAY_IMPORT) != 1:
        raise ValueError("Expected exactly one Kaggle import")
    module_name = f"g8_v53_candidates_loaded_v{version}"
    mod = ModuleType(module_name)
    sys.modules[module_name] = mod
    mod.smart_buildings_inference_server = SimpleNamespace(Policy=LocalPolicy)
    source = source.replace(GATEWAY_IMPORT, "# Supplied by local harness", 1)
    exec(compile(source, str(path), "exec"), mod.__dict__)
    if not issubclass(mod.TransferPolicy, LocalPolicy):
        raise TypeError("Unexpected notebook policy base")
    return mod
