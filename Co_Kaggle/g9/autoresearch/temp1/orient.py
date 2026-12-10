"""Find the tightest axis-aligned box obtainable by rotating a whole packing."""

import argparse
import csv
import math
from pathlib import Path

from polish import (
    HEADER, ROOT, WORK, add_clearance, decimal_rows, grid_side, groups, normalize,
    np, score, spans, write_rows,
)
from scipy.spatial import ConvexHull


def hull_vertices(placement):
    a = placement[:, 2]
    c, s = np.cos(a) / 2, np.sin(a) / 2
    corner_a = np.column_stack((c - s, s + c))
    corner_b = np.column_stack((-c - s, -s + c))
    positions = placement[:, :2]
    corners = np.vstack((positions + corner_a, positions + corner_b,
                         positions - corner_a, positions - corner_b))
    return corners[ConvexHull(corners).vertices]


def angle_minimum(placement):
    hull = hull_vertices(placement)
    edges = np.roll(hull, -1, axis=0) - hull
    period = math.pi / 2
    events = np.unique(np.r_[0.0, np.arctan2(edges[:, 1], edges[:, 0]) % period, period])
    middle = (events[:-1] + events[1:]) / 2
    axes = np.vstack((np.cos(middle), np.sin(middle)))
    widths = hull @ axes
    heights = hull @ np.vstack((-axes[1], axes[0]))
    x_vector = hull[widths.argmax(axis=0)] - hull[widths.argmin(axis=0)]
    y_vector = hull[heights.argmax(axis=0)] - hull[heights.argmin(axis=0)]
    a = x_vector[:, 0] - y_vector[:, 1]
    b = x_vector[:, 1] + y_vector[:, 0]
    roots = np.arctan2(-a, b) % math.pi
    crosses = roots[(roots > events[:-1]) & (roots < events[1:])]
    angles = np.concatenate((events, crosses))
    c, s = np.cos(angles), np.sin(angles)
    x_projected = np.ptp(hull @ np.vstack((c, s)), axis=0)
    y_projected = np.ptp(hull @ np.vstack((-s, c)), axis=0)
    lengths = np.maximum(x_projected, y_projected)
    best = int(lengths.argmin())
    return float(lengths[best]), float(angles[best])


def rotate(placement, angle):
    c, s = math.cos(angle), math.sin(angle)
    rotated = placement.copy()
    rotated[:, :2] = placement[:, :2] @ np.array([[c, -s], [s, c]])
    rotated[:, 2] -= angle
    return normalize(rotated)


def main(args):
    baseline = {}
    for n, rows in groups(args.base):
        baseline[n] = min(grid_side(n), max(spans(np.asarray(rows, dtype=float))))
    best = baseline.copy()
    selected = {}
    for path in (args.base, *args.additional):
        for n, rows in groups(path):
            pose = np.asarray(rows, dtype=float)
            side = max(spans(pose))
            if side > best.get(n, grid_side(n)) + 0.065:
                continue
            length, angle = angle_minimum(pose)
            old = best.get(n, grid_side(n))
            if length >= min(old, side) - 5e-8:
                continue
            safe = add_clearance(rotate(pose, angle))
            if safe is not None and max(spans(safe)) < old - 5e-8:
                best[n] = max(spans(safe))
                selected[n] = safe
                print(n, f"{old:.12f}", f"{best[n]:.12f}", f"{angle:.9f}", path.name)
    with (WORK / "oriented.csv").open("w", newline="") as file:
        writer = csv.writer(file, lineterminator="\n")
        writer.writerow(HEADER)
        for n, placement in sorted(selected.items()):
            write_rows(writer, n, decimal_rows(placement))
    print(f"Orientation improved {len(selected)} sizes, geometry score {score(best):.12f}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", default=ROOT / "submissions" / "submission_7.csv", type=Path)
    parser.add_argument("additional", nargs="*", type=Path)
    main(parser.parse_args())
