"""Recombine nearby packings across a cut and relax the resulting contacts."""

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import csv
import math
from pathlib import Path

from basin_search import kick, numerical_cost
from polish import (
    HEADER, ROOT, WORK, add_clearance, decimal_rows, grid_side, groups,
    normalize, np, score, spans, try_step, write_rows,
)
from pressure_search import objective, recenter, settle


def aligned(pose, target, symmetry, anchor):
    transformed = pose.copy()
    sx = -1 if symmetry & 1 else 1
    sy = -1 if symmetry & 2 else 1
    transformed *= (sx, sy, sx*sy)
    if symmetry & 4:
        transformed[:, [0, 1]] = transformed[:, [1, 0]]
        transformed[:, 2] *= -1
    transformed = normalize(transformed)
    slack = target - spans(transformed)
    transformed[:, :2] += slack * anchor
    return transformed


def cross_section(left, right, count, angle, balance):
    axis = np.array([math.cos(angle), math.sin(angle)])
    a = left[:, :2] @ axis
    b = right[:, :2] @ axis
    number = int(np.clip(round(balance * count), max(1, count-len(right)), len(left)))
    remainder = count - number
    if remainder <= 0 or remainder > len(right):
        return None
    order_a = np.argsort(a, kind="stable")[:number]
    order_b = np.argsort(b, kind="stable")[-remainder:]
    return np.vstack((left[order_a], right[order_b]))


def ranked_seeds(n, donors, length, rng, samples):
    prepared = []
    for source_n, source_id, pose in donors:
        for sym in range(8):
            for anchor in ((0.0, 0.0), (1.0, 1.0), (0.0, 1.0), (1.0, 0.0), (.5, .5)):
                prepared.append((source_n, source_id, sym, aligned(pose, length, sym, anchor)))
    angles = np.arange(16) * math.pi / 8
    ratios = (0.18, 0.28, 0.36, 0.44, 0.50, 0.56, 0.64, 0.72, 0.82)
    ranked = []
    seen = set()
    for attempt in range(samples):
        a = prepared[rng.integers(len(prepared))]
        b = prepared[rng.integers(len(prepared))]
        if a[:3] == b[:3]:
            continue
        angle = rng.choice(angles)
        ratio = rng.choice(ratios)
        pose = cross_section(a[3], b[3], n, angle, ratio)
        if pose is None:
            continue
        centers = recenter(pose, length)
        energy, _, error = objective(centers.ravel(), n, length)
        key = (round(energy, 8), round(error, 8))
        if key in seen:
            continue
        seen.add(key)
        ranked.append((energy, error, (a[0], b[0]), pose))
    ranked.sort(key=lambda t: (t[0], t[1]))
    return ranked


def search(job):
    n, baseline, goal, donors, args = job
    rng = np.random.default_rng(args.seed + n)
    target = max(math.sqrt(n), baseline - min(0.008, (baseline-goal)*0.45))
    candidates = ranked_seeds(n, donors, target, rng, args.samples)
    best_side = baseline
    best = None
    pair = ()
    beam = []
    low = math.inf
    count = min(len(candidates), args.seeds)
    for trial in range(count + (args.hops if count else 0)):
        if trial < count:
            _, _, parent, pose = candidates[trial]
        else:
            rank = min(len(beam)-1, rng.geometric(0.32)-1)
            parent = beam[rank][1]
            pose = kick(beam[rank][2], rng, float(rng.choice((0.05, 0.11, 0.20, 0.32))))
        if args.anneal:
            for slack in (0.024, 0.008, 0.0025):
                pose, _ = settle(pose, target, max(100, args.iterations // 3), -slack)
        candidate, residual = settle(pose, target, args.iterations)
        value = numerical_cost(candidate, target)
        low = min(low, value)
        if not any(abs(keep[0] - value) < 1e-10 for keep in beam):
            beam.append((value, parent, candidate))
            beam.sort(key=lambda item: item[0])
            del beam[8:]
        if residual > 0.004:
            continue
        safe = add_clearance(candidate)
        if safe is None:
            continue
        safe = try_step(normalize(safe), 0.004)
        length = max(spans(safe))
        if length < best_side - 2e-7:
            best_side, best, pair = length, safe, parent
    return n, baseline, goal, best_side, best, pair, count, low


def main(args):
    sources = []
    for path in (args.source, *args.additional):
        sources.append({n: normalize(np.asarray(r, dtype=float)) for n, r in groups(path)})
    sides = {n: min(grid_side(n), max(spans(pose))) for n, pose in sources[0].items()}
    priorities = []
    if args.target_table:
        with args.target_table.open(newline="", encoding="utf-8-sig") as file:
            for row in csv.DictReader(file):
                n = int(row["n"])
                baseline = sides.get(n, grid_side(n))
                goal = float(row["record_side"])
                if args.min_n <= n <= args.max_n and baseline - goal > 0.001:
                    priorities.append(((baseline - goal) / math.sqrt(n), n, baseline, goal))
    else:
        for n in range(args.min_n, args.max_n + 1):
            if grid_side(n)**2 == n:
                continue
            baseline = sides.get(n, grid_side(n))
            goal = max(math.sqrt(n), sides.get(n-1, grid_side(n-1)))
            if baseline > goal + 0.005:
                priorities.append(((baseline - goal) / math.sqrt(n), n, baseline, goal))
    jobs = []
    for _, n, baseline, goal in sorted(priorities, reverse=True):
        donors = {}
        for bank_id, bank in enumerate(sources):
            for m in range(max(1, n-4), min(1000, n+4) + 1):
                if m in bank:
                    pose = bank[m]
                    side = max(spans(pose))
                    if side <= baseline + 0.13 and side >= baseline - 0.18:
                        donors.setdefault((m, round(side, 6)), (m, bank_id, pose))
        if len(donors) >= 2:
            jobs.append((n, baseline, goal, list(donors.values()), args))
        if len(jobs) >= args.limit:
            break
    changes = {}
    with ((WORK / f"{args.label}_trials.csv").open("w", newline="") as log,
          ProcessPoolExecutor(max_workers=args.workers) as pool):
        reporter = csv.writer(log, lineterminator="\n")
        reporter.writerow(["n", "old_side", "record_side", "new_side", "donor_sizes",
                           "num_seeds", "best_penalty"])
        pending = [pool.submit(search, job) for job in jobs]
        for count, future in enumerate(as_completed(pending), 1):
            n, initial, target, new, solution, parent, seeds, value = future.result()
            reporter.writerow([n, initial, target, new, parent, seeds, value])
            log.flush()
            if solution is not None:
                changes[n] = solution
                sides[n] = new
                with (WORK / f"{args.label}_candidate.csv").open("w", newline="") as file:
                    writer = csv.writer(file, lineterminator="\n")
                    writer.writerow(HEADER)
                    for m, pose in sorted(changes.items()):
                        write_rows(writer, m, decimal_rows(pose))
                print(f"{n}: {initial:.9f} -> {new:.9f}, geometry score {score(sides):.10f}", flush=True)
            if count % 5 == 0 or count == len(pending):
                print(f"{count}/{len(pending)} checked, {len(changes)} gains", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=ROOT / "submissions" / "submission_7.csv")
    parser.add_argument("--additional", type=Path, nargs="*", default=[])
    parser.add_argument("--target-table", type=Path)
    parser.add_argument("--min-n", default=150, type=int)
    parser.add_argument("--max-n", default=1000, type=int)
    parser.add_argument("--limit", type=int, default=32)
    parser.add_argument("--samples", type=int, default=1500)
    parser.add_argument("--seeds", type=int, default=16)
    parser.add_argument("--hops", type=int, default=12)
    parser.add_argument("--anneal", action="store_true")
    parser.add_argument("--iterations", type=int, default=570)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--seed", type=int, default=495187)
    parser.add_argument("--label", default="soft_graft")
    main(parser.parse_args())
