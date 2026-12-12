"""Measure local bearing agreement against a within-layout shuffled label null."""
import argparse
import csv
import itertools
import json
import math
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree


def distance(angle):
    return np.abs((angle + math.pi / 4) % (math.pi / 2) - math.pi / 4)


def measure(group):
    poses = np.array([tuple(float(row[key]) for key in ("x", "y", "angle"))
                      for row in group])
    half = (abs(np.cos(poses[:, 2])) + abs(np.sin(poses[:, 2]))) / 2
    width = ((poses[:, :2] + half[:, None]).max(0)
             - (poses[:, :2] - half[:, None]).min(0)).max()
    tilted = poses[distance(poses[:, 2]) > 1e-6]
    bearing = tilted[:, 2]
    diagonal = int(np.count_nonzero(abs(distance(bearing) - math.pi / 4) < math.radians(.0001)))
    if len(tilted) < 2:
        return width, 0, 0, 0, diagonal
    i, j = cKDTree(tilted[:, :2]).query_pairs(1.15, output_type="ndarray").T
    threshold = math.radians(.5)
    matching = np.count_nonzero(distance(bearing[i] - bearing[j]) < threshold)
    permuted = (np.count_nonzero(distance(bearing[:, None] - bearing) < threshold)
                - len(bearing)) / (len(bearing) * (len(bearing) - 1))
    return width, len(i), matching, len(i) * permuted, diagonal


def summarize(rows):
    _, pairs, match, null_expected, diagonal = np.sum(rows, axis=0)
    return dict(groups=len(rows), nearby_tilted_pairs=int(pairs),
                observed=match / pairs, shuffled_label_expectation=null_expected / pairs,
                tilted_tiles_close_to_diagonal=int(diagonal))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("baseline", type=Path)
    args = parser.parse_args()
    with args.baseline.open(newline="") as file:
        rows = [measure(group) for _, group in itertools.groupby(
            csv.DictReader(file), key=lambda row: row["n"])]
    result = dict(all=summarize(rows),
                  near_grid_fraction_ge_0_97=summarize([r for r in rows if r[0] % 1 >= .97]))
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
