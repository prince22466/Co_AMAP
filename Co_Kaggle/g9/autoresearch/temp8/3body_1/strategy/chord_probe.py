"""Measure necessary cross-section loads at tile breakpoints (numeric diagnostic)."""
import argparse
import csv
import itertools
import json
from pathlib import Path

import numpy as np


def orientations(poses):
    s, c = np.abs(np.sin(poses[:, 2])), np.abs(np.cos(poses[:, 2]))
    return np.minimum(s, c), np.maximum(s, c)


def chord_probe(poses, axis, guard=1e-11):
    center = poses[:, axis]
    s, c = orientations(poses)
    outer, inner = (c + s) / 2, (c - s) / 2
    probes = np.r_[center + outer, center - outer,
                   center + inner, center - inner, center]
    # The added distance avoids awarding two near-axis edge chords due to
    # floating-point subtraction at a shared boundary. This can miss a load.
    distance = abs(probes[:, None] - center) + guard
    widths = np.minimum(1 / c, np.maximum(
        0, (outer - distance) / np.where(s > 0, c * s, 1)))
    widths[:, s == 0] = distance[:, s == 0] < outer[s == 0]
    loads = widths.sum(1)
    i = int(loads.argmax())
    return float(loads[i]), float(probes[i])


def probe(poses):
    s, c = orientations(poses)
    outer = ((s + c) / 2)[:, None]
    xy = poses[:, :2]
    box = float(((xy + outer).max(0) - (xy - outer).min(0)).max())
    pairs = [chord_probe(poses, axis) for axis in (0, 1)]
    return dict(side=box, x=pairs[0], y=pairs[1],
                slack=box-max(p[0] for p in pairs))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("s13", type=Path)
    parser.add_argument("pose_csv", type=Path, nargs="*")
    args = parser.parse_args()
    checked = {}
    with args.s13.open(newline="") as file:
        for n, rows in itertools.groupby(csv.DictReader(file), key=lambda r: int(r["n"])):
            poses = np.array([tuple(float(r[k]) for k in ("x", "y", "angle"))
                              for r in rows])
            checked[n] = probe(poses)["slack"]
    low = min(checked, key=checked.get)
    high = max(checked, key=checked.get)
    print(json.dumps(dict(baseline_groups=len(checked), minimum_slack=[low, checked[low]],
                          maximum_slack=[high, checked[high]],
                          layouts={p.name: probe(np.loadtxt(p, delimiter=","))
                                   for p in args.pose_csv}), indent=2))


if __name__ == "__main__":
    main()
