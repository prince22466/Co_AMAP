"""Use LP shadow prices to pick strained parts of a packing for local shear and rotation."""

import argparse
import csv
import math
from pathlib import Path
import time
import warnings

from neighbor_morph import centered, compression
from opencl_search import accelerator, refine
from polish import (
    HEADER, WORK, decimal_rows, groups, half_extent, normalize, np, pair_geometry, spans, write_rows,
)
from profile_baselines import SUBMISSION_8
from scipy.optimize import OptimizeWarning, linprog
from scipy.sparse import coo_matrix


def load_contacts(pose):
    """Solve the minimum-side translation LP and obtain its contact weights."""
    pose = normalize(pose)
    n = len(pose)
    i, j, _, _, ax, ay, projection, _, support = pair_geometry(pose, 1.575)
    strongest = np.argmax(np.abs(projection), axis=1)
    k = np.arange(len(i))
    sign = np.where(projection[k, strongest] < 0, -1.0, 1.0)
    normal = np.column_stack((ax[k, strongest], ay[k, strongest])) * sign[:, None]
    x, y, angle = pose.T
    half = half_extent(angle)
    tile = np.arange(n)
    side = max(spans(pose))
    count = len(k)
    side_col = np.full(n, 2*n)
    ones = np.ones(n)
    rows = np.concatenate((k, k, k, k, *(count + w*n + tile for w in (0, 1, 1, 2, 3, 3))))
    cols = np.concatenate((i, j, i+n, j+n, tile, tile, side_col, tile+n, tile+n, side_col))
    nx, ny = normal.T
    values = np.concatenate((nx, -nx, ny, -ny, -ones, ones, -ones, -ones, ones, -ones))
    rhs = np.r_[np.abs(projection[k, strongest]) - support,
                x - half, side - x - half, y - half, side - y - half]
    matrix = coo_matrix((values, (rows, cols)), shape=(count + 4*n, 2*n+1)).tocsc()
    cost = np.zeros(2*n+1)
    cost[-1] = 1.0
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", category=OptimizeWarning, message="Unrecognized options.*")
        solved = linprog(cost, A_ub=matrix, b_ub=rhs, method="highs-ds",
                         bounds=[(-0.027, 0.027)] * (2*n) + [(-0.05, 0.01)],
                         options={"threads": 1, "time_limit": 3.0})
    if not solved.success:
        return []
    force = -solved.ineqlin.marginals[:count]
    relative = np.abs(np.sin(2.0 * (angle[i] - angle[j])))
    score = force * (0.25 + 0.75 * relative)
    anchors = []
    for pair in np.argsort(-score):
        if score[pair] < 1e-8:
            break
        midpoint = (pose[i[pair], :2] + pose[j[pair], :2]) / 2
        if all(np.linalg.norm(midpoint - previous[0]) >= 2.4 for previous in anchors):
            anchors.append((midpoint, normal[pair], score[pair]))
        if len(anchors) == 10:
            break
    return anchors


def releases(pose, contacts, rng, additional=0):
    poses = []
    for k, (center, direction, _) in enumerate(contacts):
        tangent = np.array([-direction[1], direction[0]])
        relative = pose[:, :2] - center
        along = relative @ direction
        across = relative @ tangent
        patch = np.exp(-0.5 * ((along / 2.15)**2 + (across / 3.2)**2))
        shear = patch * np.tanh(along / 0.48)
        degrees = patch * np.tanh(across / 0.75)
        for sign, magnitude in ((-1, 0.16), (1, 0.16), (-1, 0.33), (1, 0.33)):
            candidate = pose.copy()
            candidate[:, :2] += sign * magnitude * shear[:, None] * tangent
            candidate[:, 2] += sign * magnitude * degrees * rng.uniform(0.55, 1.1)
            poses.append((2*k + int(sign > 0), candidate))
        for _ in range(additional):
            sign = rng.choice((-1, 1))
            magnitude = rng.uniform(0.08, 0.48)
            candidate = pose.copy()
            candidate[:, :2] += sign * magnitude * shear[:, None] * tangent
            candidate[:, :2] += rng.uniform(-0.15, 0.15) * degrees[:, None] * direction
            candidate[:, 2] += (rng.uniform(-0.25, 0.25) * degrees
                                + rng.uniform(-0.12, 0.12) * patch)
            poses.append((2*k + int(sign > 0), candidate))
    return poses


def main(args):
    with (WORK / "quick_targets.csv").open(newline="", encoding="utf-8") as file:
        records = {int(row["n"]): float(row["record_side"]) for row in csv.DictReader(file)}
    original = {n: normalize(np.asarray(rows, dtype=float)) for n, rows in groups(args.source)}
    proposals = (args.n if args.n else [n for n in records if n in original])[:args.limit]
    runtime = accelerator()
    with (WORK / f"{args.label}_trials.csv").open("w", newline="") as log, (
            WORK / f"{args.label}_candidate.csv").open("w", newline="") as output:
        writer = csv.writer(output, lineterminator="\n")
        writer.writerow(HEADER)
        reporter = csv.writer(log, lineterminator="\n")
        reporter.writerow(["n", "old_side", "new_side", "record_side", "contacts", "seeds",
                           "lp_seconds", "gpu_seconds", "cpu_seconds", "penalty"])
        for n in sorted(proposals):
            baseline = original[n]
            before = float(max(spans(baseline)))
            record = records.get(n, before - 0.007)
            target = max(math.sqrt(n), before - min(args.max_shrink, (before - record) * 0.45))
            rng = np.random.default_rng(325771 + n)
            started = time.perf_counter()
            contacts = load_contacts(baseline)
            lp = time.perf_counter() - started
            seeds = [(m, centered(pose)) for m, pose in releases(baseline, contacts, rng, args.additional)]
            if not seeds:
                reporter.writerow([n, before, before, record, 0, 0, lp, 0, 0, ""])
                log.flush()
                continue
            started = time.perf_counter()
            poses = compression(runtime, seeds, target, n, args.scale)
            gpu = time.perf_counter() - started
            started = time.perf_counter()
            after, winner, penalty = refine(poses, n, target, before, 650, args.cpu_top, False)
            cpu = time.perf_counter() - started
            reporter.writerow([n, before, after, record, len(contacts), len(seeds), lp, gpu, cpu, penalty])
            log.flush()
            if winner is not None:
                write_rows(writer, n, decimal_rows(winner))
                output.flush()
            print(f"{n} {before:.10f} -> {after:.10f} contacts {len(contacts)} seeds {len(seeds)} "
                  f"LP {lp:.2f}s GPU batch {gpu:.2f}s CPU refine {cpu:.2f}s penalty {penalty:.3e}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=SUBMISSION_8)
    parser.add_argument("--n", nargs="+", type=int)
    parser.add_argument("--limit", type=int, default=20)
    parser.add_argument("--scale", type=float, default=0.8)
    parser.add_argument("--cpu-top", type=int, default=2)
    parser.add_argument("--max-shrink", type=float, default=0.004)
    parser.add_argument("--additional", type=int, default=0)
    parser.add_argument("--label", default="contact_release")
    main(parser.parse_args())
