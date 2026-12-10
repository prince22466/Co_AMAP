"""Explore new junction geometries by holding a tilted group's new angle."""

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import csv
import math
from pathlib import Path

import numpy as np
from scipy.optimize import minimize

from autoresearch.common.certify_deltas import MIN_SIDE_GAIN, load_reference
from autoresearch.common.geometry import groups, save_candidates
from autoresearch.common.polish import add_clearance, decimal_rows, linear_step, spans
from autoresearch.common.score_official import verify
from autoresearch.temp2.rigid_seeds import contacting_groups
from autoresearch.temp2.search_gpu import Pressure, recenter
from autoresearch.temp4.balance_bands import BASELINE, DATED, N, ROOT
from autoresearch.temp4.fit_junction import REGION, TARGET, evaluate, fit


OFFSETS = (-0.045, -0.027, -0.016, -0.009, -0.004, 0.004, 0.009, 0.016, 0.032)


def pinned_pressure(native, pose, box, group, iterations):
    centered = recenter(pose, box)
    state = centered.ravel().copy()
    free = np.ones(len(state), dtype=bool)
    free[3 * group + 2] = False

    def objective(values):
        state[free] = values
        energy, gradient, _ = native.objective(state, len(centered), box)
        return energy, gradient[free]

    result = minimize(objective, state[free], method="L-BFGS-B", jac=True,
                      options={"gtol": 1e-10, "ftol": 1e-16, "maxiter": iterations, "maxls": 30})
    state[free] = result.x
    return state.reshape(-1, 3)


def seek(library, name, pose, group, index, angle):
    native = Pressure(library)
    pose = recenter(pose, TARGET).copy()
    middle = pose[group, :2].mean(axis=0)
    c, s = math.cos(angle), math.sin(angle)
    pose[group, :2] = (pose[group, :2] - middle) @ np.array(((c, s), (-s, c))) + middle
    pose[group, 2] += angle
    pose = pinned_pressure(native, pose, TARGET + 0.012, group, 450)
    pose = pinned_pressure(native, pose, TARGET, group, 850)
    pose, key = evaluate(native, pose, TARGET)
    initial = key[0]
    for angle_trust, shift in ((0.012, 0.025), (0.004, 0.009), (0.0015, 0.0025)):
        for _ in range(3):
            step = linear_step(pose, angle_trust, release_upright=True, method="highs-ipm", fixed_side=TARGET,
                               position_trust=shift, fixed_angles=group)
            if step is None:
                break
            new_pose, new_key = min(
                (evaluate(native, pose + scale * step, TARGET) for scale in (0.0, 0.25, 0.5, 1.0)),
                key=lambda outcome: outcome[1],
            )
            if new_key >= key:
                break
            pose, key = new_pose, new_key
    safe = add_clearance(pose)
    side = float(max(spans(safe))) if safe is not None else math.inf
    return (name, index, len(group), angle, initial, key[0], key[1], side), pose, safe


def groups_at_junction(pose):
    turned = np.abs(pose[:, 2]) > 0.15
    distance = np.abs(pose[:, :2] - REGION).max(axis=1)
    options = [np.flatnonzero(turned & (distance < radius)) for radius in (2.1, 3.2)]
    clustered = [indices for indices in contacting_groups(pose) if np.all(turned[indices])]
    options.extend(sorted(clustered, key=lambda inds: np.median(distance[inds]))[:2])
    seen = set()
    for indices in options:
        key = tuple(indices)
        if len(key) >= 3 and key not in seen:
            seen.add(key)
            yield indices


def run(args):
    _, lengths, layouts = load_reference(BASELINE, DATED / "submission_9.json", DATED / "submission_9_verified_sides.csv")
    before = float(lengths[N])
    incumbent = np.asarray(layouts[N], dtype=float)
    seeds = [("incumbent", incumbent)]
    for path in args.extra:
        seeds.append((path.stem, np.asarray(dict(groups(path))[N], dtype=float)))
    args.output.mkdir(parents=True, exist_ok=False)
    library = args.library.resolve()
    ordered = []
    with (ProcessPoolExecutor(max_workers=args.workers) as pool,
          (args.output / "pinned_trials.csv").open("x", encoding="utf-8", newline="") as file):
        writer = csv.writer(file, lineterminator="\n")
        writer.writerow(("source", "group", "tiles", "angle", "initial_violation", "final_violation", "loss",
                         "clearance_side"))
        jobs = [pool.submit(seek, library, name, pose, group, index, angle)
                for name, pose in seeds for index, group in enumerate(groups_at_junction(recenter(pose, TARGET)))
                for angle in OFFSETS]
        for i, future in enumerate(as_completed(jobs), 1):
            row, pose, safe = future.result()
            writer.writerow(row)
            file.flush()
            if safe is not None and row[-1] < before - MIN_SIDE_GAIN:
                saved = list(decimal_rows(safe))
                _, _, side, _ = verify((N, saved))
                if side is not None and float(side) < before - MIN_SIDE_GAIN:
                    save_candidates(args.output / f"pinned_{i:03d}.csv", {N: saved})
                    print(f"Verified pinned side {side}", flush=True)
            ordered.append((row, pose))
            if i % 8 == 0 or i == len(jobs):
                print(f"Pinned angle tests: {i}/{len(jobs)}", flush=True)

    leaders = sorted(ordered, key=lambda item: item[0][5:7])[:args.deep]
    np.savez_compressed(args.output / "shortlist.npz", poses=[row[1] for row in leaders])
    with (ProcessPoolExecutor(max_workers=args.workers) as pool,
          (args.output / "released_trials.csv").open("x", encoding="utf-8", newline="") as file):
        writer = csv.writer(file, lineterminator="\n")
        writer.writerow(("source", "variant", "initial_violation", "final_violation", "loss", "lp_trials",
                         "clearance_side", "verified_side", "reason"))
        jobs = [pool.submit(fit, library, f"{row[0]}_group{row[1]}_offset{row[3]}", pose, 0, 3709+i, 7)
                for i, (row, pose) in enumerate(leaders)]
        for i, future in enumerate(as_completed(jobs), 1):
            row, feasible, _ = future.result()
            side = None
            reason = ""
            if feasible is not None and row[-1] < before - MIN_SIDE_GAIN:
                coordinates = list(decimal_rows(feasible))
                _, _, side, reason = verify((N, coordinates))
                if side is not None and float(side) < before - MIN_SIDE_GAIN:
                    save_candidates(args.output / f"released_{i:03d}.csv", {N: coordinates})
                    print(f"Verified released side {side}", flush=True)
            writer.writerow((*row, side, reason))
            file.flush()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--library", type=Path, default=ROOT / "temp1/pressure.dll")
    parser.add_argument("--extra", type=Path, nargs="*", default=())
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--deep", type=int, default=8)
    args = parser.parse_args()
    if min(args.workers, args.deep) < 1:
        parser.error("workers and deep must be positive")
    run(args)
