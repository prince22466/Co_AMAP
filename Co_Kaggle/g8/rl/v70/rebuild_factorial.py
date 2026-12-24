"""Reproduce the *development* factorial candidates, without selecting a submission."""
from pathlib import Path
import argparse
import ast
import hashlib
import json

from build import render, BASE_SHA256

HERE = Path(__file__).resolve().parent
W = HERE / "experiments/warm_inverse"
T = HERE / "experiments/tank_hold"
LOCK = json.loads((W / "factorial_lock.json").read_bytes())


def sha(data):
    return hashlib.sha256(data).hexdigest()


def methods(overlay):
    actor, = [c for c in ast.parse(overlay).body if isinstance(c, ast.ClassDef)]
    if actor.name != "AdaptiveBuildingActor":
        raise ValueError("unexpected wrapper")
    return [f.name for f in actor.body if isinstance(f, ast.FunctionDef)]


def frozen_arms(baseline):
    """Both source hashes and disjoint wrappers must match measured arms."""
    assert sha(baseline) == BASE_SHA256
    inverse, tank = (W / "equal3.py").read_bytes(), (T / "tank_hold.py").read_bytes()
    assert sha(inverse) == LOCK["inverse_sha"] and sha(tank) == LOCK["tank_sha"]
    assert methods(inverse) == LOCK["inverse_methods"]
    assert methods(tank) == LOCK["tank_methods"]
    assert not set(methods(inverse)).intersection(methods(tank))
    combined = inverse + b"\n\n" + tank
    assert (W / "equal3_hold.py").read_bytes() == combined
    assert (W / "hold_only_frozen.py").read_bytes() == tank
    title = "".join(json.loads(baseline)["cells"][0]["source"])
    out = {k: render(baseline, overlay.decode(), title) for k, overlay in
           (("equal3", inverse), ("hold_only_frozen", tank), ("equal3_hold", combined))}
    assert sha(out["equal3_hold"]) == LOCK["equal3_hold_ipynb_sha"]
    assert sha(out["hold_only_frozen"]) == LOCK["hold_only_ipynb_sha"]
    # Preserve the measured notebook bytes, including historical V68 header.
    assert sha(out["equal3"]) == "ba985b04a306497c7fc5307c8fa026b366e3d48a50e98bf5f88f6b87a5f4c079"
    return out


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--baseline", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True, help="New empty research directory")
    args = p.parse_args()
    arms = frozen_arms(args.baseline.read_bytes())
    args.out.mkdir(exist_ok=False, parents=True)
    for k, b in arms.items():
        f = args.out / (k + ".ipynb")
        f.write_bytes(b)
        print(f"{sha(b)}  {f}")
