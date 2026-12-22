"""Diagnostic upper-width repair: use clean address-derived angle flags, never previous target words.
Not a qualified candidate: width may exceed the competition cap.
"""

import argparse, re, collections, shutil, json
from pathlib import Path
import numpy as np, kickmix as km
from dfthcsos.scoreinfra.circuits import load_circuits

PAIRS = [(0, 1), (0, 2), (1, 2), (0, 3), (1, 3)]


def build(c, k):
    if not k:
        return c
    lines = str(c).splitlines()
    i = next(
        i
        for i, s in enumerate(lines)
        if not (s.startswith("APPEND_TO_REGISTER") or s.startswith("REGISTER "))
    )
    assert (
        set(lines[i : i + 5])
        == set(lines[-5:])
        == set("CX q%d q%d" % (16 + 7 * j, 17 + 7 * j) for j in range(5))
    )
    middle = lines[i + 5 : -5]
    end = lines[-5:]
    upper = {17 + j * 7: j for j in range(5)}
    uses = set(
        q for s in middle for q in map(int, re.findall(r"\bq(\d+)\b", s)) if q in upper
    )
    slots = {q: 128 + i for i, q in enumerate(sorted(uses))}
    middle = [
        re.sub(
            r"\bq(\d+)\b",
            lambda m: "q%d" % slots.get(int(m.group(1)), int(m.group(1))),
            s,
        )
        for s in middle
    ]
    init = []
    del_ = []
    newbit = 1 + max(
        [0] + [int(x) for l in lines for x in re.findall(r"\bb(\d+)\b", l)]
    )
    for q, n in slots.items():
        p, b = PAIRS[upper[q]]
        init.append(f"CCX q{p} q{b} q{n}")
        del_.extend([f"HMR q{n} b{newbit}", f"CZ q{p} q{b} if b{newbit}"])
        newbit += 1
    return km.Circuit("\n".join(lines[: i + 5] + init + middle + del_ + end))


def main():
    a = argparse.ArgumentParser(description=__doc__)
    a.add_argument("--candidate", type=Path, required=True)
    a.add_argument("--out", type=Path, required=True)
    args = a.parse_args()
    args.out.mkdir(exist_ok=True)
    if any(args.out.iterdir()):
        a.error("output must be empty")
    shutil.copyfile(args.candidate / "submission.npz", args.out / "submission.npz")
    for k, c in enumerate(load_circuits(args.candidate)):
        n = build(c, k)
        n.to_file(str(args.out / f"angle_k_{k}.kmb"), format="kmb")
        print(k, n.num_qubits, n.operation_statistics().num_toffoli_like, flush=True)


if __name__ == "__main__":
    main()
