"""Generate an exact non-J=5 chemistry lookup family using compile_xor.build."""

import argparse
import json
import shutil
from pathlib import Path

import numpy as np
from compile_xor import build
from dfthcsos.example_submission.angle_k_reference_circuit import batch_deltas


def main():
    a = argparse.ArgumentParser(description=__doc__)
    a.add_argument("--candidate", required=True, type=Path)
    a.add_argument("--out", required=True, type=Path)
    a.add_argument("--batch", required=True, type=int)
    a.add_argument("--split", required=True, type=int)
    a.add_argument("--brot", default=7, type=int)
    o = a.parse_args()
    o.out.mkdir(exist_ok=True, parents=True)
    if any(o.out.iterdir()):
        a.error("output must be empty")
    with np.load(o.candidate / "submission.npz", allow_pickle=False) as z:
        angles = z["angle_words"]
    actual = []
    for k, d in enumerate(batch_deltas(angles, o.batch)):
        c = build(d, brot=o.brot, low=o.split)
        c.to_file(o.out / f"angle_k_{k}.kmb", format="kmb")
        actual.append(
            {"k": k, "Q": c.num_qubits, "T": c.operation_statistics().num_toffoli_like}
        )
    shutil.copyfile(o.candidate / "submission.npz", o.out / "submission.npz")
    print(json.dumps(actual, indent=2))


if __name__ == "__main__":
    main()
