"""Numerically bound adding a tile without rearranging an archived donor."""
import argparse
import csv
import hashlib
import itertools
import json
import math
from pathlib import Path

import numpy as np
from autoresearch.common.metric_v20 import evaluate_single_puzzle


def half(angle):
    return (abs(np.cos(angle)) + abs(np.sin(angle))) / 2


def screen(poses, side, spacing=.036, bins=36):
    halfwidth = half(poses[:, 2, None])
    lo = (poses[:, :2] - halfwidth).min(0)
    hi = (poses[:, :2] + halfwidth).max(0)
    # Symmetrically relax walls to cover any translated, unchanged donor.
    box = 2 * side - (hi - lo)
    poses = poses.copy()
    poses[:, :2] += (box - hi - lo) / 2
    cells = np.ceil(box / spacing).astype(int)
    step = box / cells
    x, y = np.meshgrid(*[step[k] * (np.arange(cells[k]) + .5) for k in (0, 1)])
    probes = np.c_[x.ravel(), y.ravel()]
    a = poses[:, 2]
    best = -math.inf
    for bearing in np.linspace(0, np.pi / 2, bins, endpoint=False):
        axes = np.c_[a, a + np.pi/2, np.full(len(a), bearing),
                     np.full(len(a), bearing + np.pi/2)]
        ux, uy = np.cos(axes), np.sin(axes)
        h_fixed, h_new = half(a[:, None] - axes), half(bearing - axes)
        for points in np.array_split(probes, 8):
            dx = points[:, None] - poses[None, :, :2]
            projected = abs(dx[:, :, 0, None]*ux + dx[:, :, 1, None]*uy)
            allowable = ((projected - h_fixed) / h_new).max(2).min(1)
            walls = np.minimum(points, box - points).min(1) / half(bearing)
            best = max(best, float(np.minimum(allowable, walls).max()))
    # An entrant contains the concentric bearing-snapped square divided by
    # cos(delta)+sin(delta); moving its center to a mesh point costs at most
    # twice the Euclidean covering radius in side length.
    delta = np.pi / (4 * bins)
    upper = (best + np.linalg.norm(step) + 1e-8) * (np.cos(delta) + np.sin(delta))
    return dict(sample_max=best, guarded_upper=float(upper), centers=cells.tolist(), angles=bins)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("baseline", type=Path)
    args = parser.parse_args()
    pairs = ((28, 29), (54, 55))
    include = {i for ns in pairs for i in ns}
    data = {}
    with args.baseline.open(newline="") as file:
        for size, rows in itertools.groupby(csv.DictReader(file), key=lambda r: int(r["n"])):
            if size in include:
                data[size] = list(rows)
    out = []
    for donor, target in pairs:
        _, _, exact_side, status = evaluate_single_puzzle(target, data[target])
        if status != "ok":
            raise ValueError(f"{target}: {status}")
        grid = math.ceil(math.sqrt(target))
        gate = grid - .9 * (grid - float(exact_side))
        poses = np.array([tuple(float(r[k]) for k in ("x", "y", "angle"))
                          for r in data[donor]])
        out.append(dict(donor=donor, target=target, target_side=exact_side,
                        gate_90_percent=gate, screened_side=gate+1e-5,
                        **screen(poses, gate+1e-5)))
    print(json.dumps(dict(baseline_sha256=hashlib.sha256(args.baseline.read_bytes()).hexdigest(),
                          scope="guarded floating point; donor may translate, not rotate",
                          pairs=out), indent=2))


if __name__ == "__main__":
    main()
