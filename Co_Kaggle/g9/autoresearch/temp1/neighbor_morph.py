"""Transfer contact regions from neighboring puzzle sizes and relax them on OpenCL."""

import argparse
import csv
import itertools
import math
from pathlib import Path
import time

from opencl_search import accelerator, evolve, refine
from polish import HEADER, WORK, decimal_rows, groups, normalize, np, spans, write_rows
from pressure_search import objective, recenter
from scipy.optimize import linear_sum_assignment
from scipy.spatial import cKDTree
from scipy.spatial.distance import cdist


def centered(pose):
    result = normalize(pose)
    result[:, :2] -= spans(result) / 2
    return result


def fold(angles):
    return (angles + np.pi / 4) % (np.pi / 2) - np.pi / 4


def orientations(donor):
    for swap, sx, sy in itertools.product((False, True), (1, -1), (1, -1)):
        result = donor.copy()
        if swap:
            result[:, :2] = result[:, 1::-1]
        result[:, :2] *= [sx, sy]
        result[:, 2] *= sx * sy * (-1 if swap else 1)
        yield result


def transfer(base, donor, base_side):
    """Align two poses while letting unmatched base tiles keep their slots."""
    ratio = base_side / max(spans(donor))
    base_tree = cKDTree(base[:, :2])
    ranked = []
    for orient in orientations(donor):
        xy = orient[:, :2] * ratio
        mismatch = base_tree.query(xy)[0].mean() + cKDTree(xy).query(base[:, :2])[0].mean()
        ranked.append((mismatch, orient))
    fitted = min(ranked, key=lambda row: row[0])[1]
    distances = cdist(base[:, :2], fitted[:, :2] * ratio, metric="sqeuclidean")
    differences = fold(fitted[None, :, 2] - base[:, None, 2])
    i, j = linear_sum_assignment(distances + 0.18 * differences**2)
    delta = np.zeros_like(base)
    delta[i, :2] = fitted[j, :2] - base[i, :2]
    delta[i, 2] = differences[i, j]
    return delta, i


def seed_poses(n, base, donors, base_side, rng):
    seeds = []
    sizes = [m for m in donors if abs(n - m) <= 5 and m != n]
    sizes.sort(key=lambda m: (abs(n - m), m))
    for m in sizes[:8]:
        delta, matched = transfer(base, donors[m], base_side)
        sizes_of_moves = np.linalg.norm(delta[matched], axis=1)
        if np.max(sizes_of_moves) < 1e-5:
            continue
        central = matched[np.argsort(sizes_of_moves)[-min(14, len(matched)):]]
        seeds.extend([(m, base + 0.48 * delta), (m, base + 0.88 * delta)])
        for index in rng.choice(central, min(2, len(central)), replace=False):
            displacement = base[:, :2] - base[index, :2]
            fraction = np.exp(-np.sum(displacement**2, axis=1) / (2 * 3.2**2))
            seeds.append((m, base + fraction[:, None] * delta))
    return seeds


def compression(runtime, seeds, target, n, scale):
    families = [m for m, _ in seeds]
    poses = np.asarray([pose for _, pose in seeds])
    for cycle, extra in enumerate((0.07, 0.025, 0.0)):
        length = target + extra
        posed = np.asarray([recenter(pose, length) for pose in poses])
        poses = evolve(runtime, posed, length, scale)
        if cycle == 0:
            champions = {}
            for m, pose in zip(families, poses, strict=True):
                framed = recenter(pose, length)
                energy, _, _ = objective(framed.ravel(), n, length)
                if m not in champions or energy < champions[m][0]:
                    champions[m] = energy, pose
            poses = np.asarray([pose for _, pose in champions.values()])
    return poses


def main(args):
    with (WORK / "quick_targets.csv").open(newline="", encoding="utf-8") as file:
        records = {int(row["n"]): float(row["record_side"]) for row in csv.DictReader(file)}
    original = {n: centered(np.asarray(rows, dtype=float)) for n, rows in groups(args.source)}
    proposals = (args.n if args.n else [n for n in records if n in original])[:args.limit]
    runtime = accelerator()
    with (WORK / "neighbor_morph_trials.csv").open("w", newline="") as log, (
            WORK / "neighbor_morph_candidate.csv").open("w", newline="") as output:
        writer = csv.writer(output, lineterminator="\n")
        writer.writerow(HEADER)
        reporter = csv.writer(log, lineterminator="\n")
        reporter.writerow(["n", "old_side", "new_side", "record_side", "seeds",
                           "gpu_seconds", "cpu_seconds", "penalty"])
        for n in sorted(proposals):
            baseline = original[n]
            before = float(max(spans(baseline)))
            record = records.get(n, before - 0.007)
            target = max(math.sqrt(n), before - min(0.004, (before - record) * 0.45))
            rng = np.random.default_rng(625091 + n)
            seeds = seed_poses(n, baseline, original, before, rng)
            if not seeds:
                continue
            started = time.perf_counter()
            poses = compression(runtime, seeds, target, n, args.scale)
            gpu = time.perf_counter() - started
            started = time.perf_counter()
            after, winner, penalty = refine(poses, n, target, before, 650, args.cpu_top, False)
            cpu = time.perf_counter() - started
            reporter.writerow([n, before, after, record, len(seeds), gpu, cpu, penalty])
            log.flush()
            if winner is not None:
                write_rows(writer, n, decimal_rows(winner))
                output.flush()
            print(f"{n} {before:.10f} -> {after:.10f} seeds {len(seeds)} "
                  f"GPU batch {gpu:.2f}s CPU refine {cpu:.2f}s penalty {penalty:.3e}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=WORK / "best_candidate.csv")
    parser.add_argument("--n", nargs="+", type=int)
    parser.add_argument("--limit", type=int, default=24)
    parser.add_argument("--scale", type=float, default=0.8)
    parser.add_argument("--cpu-top", type=int, default=3)
    main(parser.parse_args())
