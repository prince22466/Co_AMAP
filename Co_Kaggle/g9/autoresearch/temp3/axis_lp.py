"""Solve a restricted packing LP by longest paths with the tilted squares fixed."""

import argparse
import csv
from pathlib import Path

import numpy as np

from autoresearch.common.axis_lp import AxisModel, reflow
from autoresearch.common.geometry import grid_side, groups, save_candidates
from autoresearch.common.polish import decimal_rows, normalize, pair_geometry, spans
from autoresearch.common.score_official import load_sides


def controls():
    grid = np.array([(0.51 + 1.02 * x, 0.51 + 1.015 * y, 0.0) for x in range(3) for y in range(3)])
    irregular = np.vstack((grid, (4.0, 1.3, 0.54)))
    for pose in (grid, irregular):
        for axis in (0, 1):
            model = AxisModel(normalize(pose), axis)
            answer = model.solve()
            reference = model.compare_highs()
            if answer is None or not reference.success:
                raise RuntimeError("Both solvers should return a feasible control")
            objective = (answer[:, axis] + model.extent).max()
            _, _, _, _, _, _, dot, _, support = pair_geometry(answer, 1.42)
            if abs(objective - reference.fun) > 2e-8 or np.any(np.max(np.abs(dot), axis=1) < support):
                raise RuntimeError("Difference LP disagrees with HiGHS or returned an overlap")
    result, _ = reflow(grid)
    if max(spans(result)) > 3.000001:
        raise RuntimeError("Grid did not close to side three")
    print("Four difference LP objectives match HiGHS, and the stretched grid closes")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    parser.add_argument("--sides", type=Path, default=Path("autoresearch/temp2/best/submission_details.csv"))
    parser.add_argument("--out", type=Path)
    parser.add_argument("--snap", type=float, default=0.0, help="Straighten angles within this radian tolerance")
    parser.add_argument("inputs", nargs="*", type=Path)
    args = parser.parse_args()
    if args.check:
        controls()
    else:
        if not args.inputs or args.out is None:
            parser.error("provide input CSVs and --out")
        if not 0 <= args.snap <= 0.01:
            parser.error("--snap must be between 0 and 0.01 radians")
        lengths = load_sides(args.sides)
        winners, limits = {}, {}
        args.out.mkdir(parents=True, exist_ok=False)
        with (args.out / "trials.csv").open("w", encoding="utf-8", newline="") as handle:
            writer = csv.writer(handle)
            writer.writerow(("n", "source", "reference", "initial", "final", "steps", "model_seconds", "movable", "snap"))
            for path in args.inputs:
                for n, rows in groups(path):
                    pose = np.asarray(rows, dtype=float)
                    result, steps = reflow(pose, args.snap)
                    old = float(lengths[n] or grid_side(n))
                    before, after = max(spans(pose)), max(spans(result))
                    movable = int((np.abs(normalize(pose)[:, 2]) <= args.snap).sum())
                    writer.writerow((n, path.name, old, before, after, len(steps), sum(step[2] for step in steps),
                                     movable, args.snap))
                    if after < limits.get(n, old) - 1e-8:
                        limits[n], winners[n] = after, list(decimal_rows(result))
        save_candidates(args.out / "offers.csv", winners)
        print(f"Axis LP produced {len(winners)} floating-point offers")
