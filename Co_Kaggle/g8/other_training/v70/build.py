"""Reproduce the standalone submission notebook from exact V68 plus the selected overlay."""
from __future__ import annotations

import argparse
from hashlib import sha256
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
SUBMISSIONS = HERE.parents[1] / "submissions"
V68 = SUBMISSIONS / "submission-nb - Version 68.ipynb"
V70 = SUBMISSIONS / "submission-nb - Version 70.ipynb"
BASE_REF = "dcde8b1401ed4f2089d5afff256dc84ca5e40df3"
BASE_SHA256 = "88d8446e7c6e91ad6fab7f4fd1851f2ba98203404bd299df70f18d099e5dd13e"
GATEWAY = "smart_buildings_inference_server.SmartBuildingsInferenceServer(TransferPolicy).run()"


def render(baseline: bytes, overlay: str, title: str) -> bytes:
    """Append reviewed Python definitions before the untouched competition gateway cell."""
    if sha256(baseline).hexdigest() != BASE_SHA256:
        raise ValueError(f"V68 must match repo main {BASE_REF}")
    nb = json.loads(baseline)
    intro, policy, gateway = nb["cells"]
    if [c["cell_type"] for c in nb["cells"]] != ["markdown", "code", "code"]:
        raise ValueError("unexpected source cell layout")
    if "".join(gateway["source"]).strip() != GATEWAY:
        raise ValueError("gateway instruction changed")
    if not overlay.strip() or not title.strip():
        raise ValueError("empty controller/title")
    if any(c.get("outputs") for c in nb["cells"]):
        raise ValueError("unexpected stored notebook outputs")
    code = "".join(policy["source"]) + "\n\n" + overlay
    compile(code, "<V70-policy>", "exec")
    intro["source"] = title.splitlines(keepends=True)
    policy["source"] = code.splitlines(keepends=True)
    return (json.dumps(nb, ensure_ascii=False, indent=1) + "\n").encode()


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--baseline", type=Path, default=V68)
    ap.add_argument("--overlay", type=Path, default=HERE / "experiments/tank_hold/tank_hold.py")
    ap.add_argument("--title", type=Path, help="Optional experimental markdown; omitted for frozen V70 byte identity")
    ap.add_argument("--output", type=Path, default=V70)
    ap.add_argument("--check", action="store_true", help="Compare existing bytes; never write")
    a = ap.parse_args()
    if a.output.resolve() in {a.baseline.resolve(), a.overlay.resolve()} | ({a.title.resolve()} if a.title else set()):
        ap.error("refusing to overwrite an input")
    if a.output.suffix != ".ipynb":
        ap.error("output must end in .ipynb")
    baseline = a.baseline.read_bytes()
    title = a.title.read_text() if a.title else "".join(json.loads(baseline)["cells"][0]["source"])
    artifact = render(baseline, a.overlay.read_text(), title)
    if a.check:
        if a.output.read_bytes() != artifact:
            raise SystemExit("notebook differs from deterministic build")
    else:
        a.output.write_bytes(artifact)
    print(f"{sha256(artifact).hexdigest()}  {a.output}")


if __name__ == "__main__":
    main()
