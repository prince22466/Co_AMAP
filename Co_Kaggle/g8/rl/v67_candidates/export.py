"""Generate standalone competition notebooks from exact V67 and local overlays."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
from types import SimpleNamespace

from Co_Kaggle.g8.rl.common.simulator import LocalPolicy

HERE = Path(__file__).resolve().parent
SUBMISSIONS = HERE.parents[1] / "submissions"
V67_SHA256 = "c78c2e8ae22bc625767cd1ec65b79dff7f4de826efa63d8aa9f43ff2d09615ad"
OVERLAYS = {68: ("holiday68.py", "v68.py"), 69: ("v69.py",)}
TITLES = {68: "Observed room recovery and guarded holiday inference",
          69: "Measured-tank and shared-boiler planning"}


def notebook_path(version):
    return SUBMISSIONS / f"submission-nb - Version {version}.ipynb"


def baseline():
    raw = notebook_path(67).read_bytes()
    if sha256(raw).hexdigest() != V67_SHA256:
        raise ValueError("V67 changed: pin and review the new baseline before exporting")
    notebook = json.loads(raw)
    if [c["id"] for c in notebook["cells"]] != ["v35-overview", "v35-policy", "v35-server"]:
        raise ValueError("Unexpected V67 cell layout")
    return notebook


def render(version):
    data = baseline()
    intro, controller, _gateway = data["cells"]
    intro["source"] = [
        f"# Version {version} · {TITLES[version]}\n",
        "\n",
        "Independent experimental candidate from exact V67. Generated from "
        "`Co_Kaggle/g8/rl/v67_candidates`; see its README for results and limits.\n",
    ]
    if version == 69:
        from .v69_hooks import instrument

        controller["source"] = instrument("".join(controller["source"])).splitlines(keepends=True)
    overlays = []
    for name in OVERLAYS[version]:
        source = (HERE / name).read_text(encoding="utf-8").rstrip()
        overlays.append(f"# --- {name} ---\n{source}\n")
    controller["source"] += ("\n\n" + "\n".join(overlays)).splitlines(keepends=True)
    compile("".join(controller["source"]), notebook_path(version).name, "exec")
    return (json.dumps(data, ensure_ascii=False, indent=1) + "\n").encode()


def load_controller(version):
    """Load exact executable controller code without launching Kaggle's gateway."""
    data = baseline() if version == 67 else json.loads(render(version))
    source = "".join(data["cells"][1]["source"])
    kaggle_import = "from kaggle_evaluation import smart_buildings_inference_server"
    if source.count(kaggle_import) != 1:
        raise ValueError("Expected one Kaggle import")
    scope = {"__name__": f"v67_candidate_{version}",
             "smart_buildings_inference_server": SimpleNamespace(Policy=LocalPolicy)}
    exec(compile(source.replace(kaggle_import, ""), notebook_path(version).name, "exec",
                 dont_inherit=True), scope)
    return scope


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    for version in OVERLAYS:
        target = notebook_path(version)
        expected = render(version)
        if args.check:
            if target.read_bytes() != expected:
                parser.error(f"{target.name} is stale")
        else:
            target.write_bytes(expected)


if __name__ == "__main__":
    main()
