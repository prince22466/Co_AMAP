"""Use local region moves and pressure relaxation to explore small packings."""

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import csv
import math
from pathlib import Path

from polish import (
    HEADER, ROOT, WORK, add_clearance, decimal_rows, grid_side, groups,
    normalize, np, pair_geometry, score, spans, try_step, write_rows,
)
from pressure_search import deletion_seeds, insertion_seeds, objective, settle


def random_grid(n, rng):
    k = grid_side(n)
    m = np.arange(k, dtype=float) + 0.5
    centers = np.stack(np.meshgrid(m, m), axis=-1).reshape(-1, 2)
    deficit = k*k - n
    # Keep a mixture of connected holes, missing corners and isolated vacancies.
    direction = rng.integers(0, 3)
    pivot = rng.uniform(0, k, 2)
    if direction == 0:
        discard = rng.choice(k*k, deficit, replace=False)
    else:
        d = np.linalg.norm(centers - pivot, axis=1)
        discard = np.argsort(d + rng.uniform(0, 0.9 if direction == 1 else 2.5, len(d)))[:deficit]
    centers = np.delete(centers, discard, axis=0)
    offsets = rng.uniform(-0.2, 0.2, centers.shape)
    if rng.random() < 0.6:
        center = rng.uniform(0.25*k, 0.75*k, 2)
        arc = np.linalg.norm(centers - center, axis=1) < rng.uniform(1, k/2)
        angles = np.where(arc, rng.uniform(-0.7, 0.7), 0.0) + rng.normal(0, 0.04, n)
    else:
        angles = rng.normal(0, rng.uniform(0.02, 0.35), n)
    return np.column_stack((centers + offsets, angles))


def stress_centers(placement):
    n = len(placement)
    i, j, _, _, _, _, dot, _, support = pair_geometry(placement, 1.5)
    violation = np.maximum(0, support - np.max(np.abs(dot), axis=1))
    stress = np.full(n, 2e-6)
    np.add.at(stress, i, violation)
    np.add.at(stress, j, violation)
    return stress / stress.sum()


def kick(pose, rng, amplitude):
    jittered = pose.copy()
    n = len(jittered)
    weights = stress_centers(jittered)
    loc = jittered[rng.choice(n, p=weights), :2]
    delta = jittered[:, :2] - loc
    radius = rng.uniform(0.4, max(1.7, np.sqrt(n) / 2))
    g = np.maximum(0, 1.0 - np.linalg.norm(delta, axis=1) / radius)
    mode = rng.integers(0, 5)
    if mode == 0:
        # Rotate a subpacking about its centre as a rigid unit.
        angle = rng.uniform(-1, 1) * amplitude * 2.2
        c, s = math.cos(angle), math.sin(angle)
        inside = g > 0
        jittered[inside, :2] = loc + delta[inside] @ np.array([[c, s], [-s, c]])
        jittered[inside, 2] += angle
    elif mode == 1:
        # Shift a stripe along its long direction.
        long_axis = rng.integers(0, 2)
        stripe = np.abs(delta[:, 1 - long_axis]) <= rng.uniform(0.2, 1.4)
        jittered[stripe, long_axis] += rng.uniform(-1.5, 1.5) * amplitude
        jittered[stripe, 2] += rng.uniform(-1, 1) * amplitude
    elif mode == 2:
        # Pivot the local orientations without translating the entire region.
        jittered[:, 2] += g * rng.uniform(-2.2, 2.2) * amplitude
        jittered[:, :2] += g[:, None] * rng.normal(0, amplitude / 3, (n, 2))
    elif mode == 3:
        # Relocate the most obstructed tile to an opening in the other tiles.
        take = rng.choice(n, p=weights)
        inserts = insertion_seeds(np.delete(jittered, take, axis=0), max(spans(pose)), 3)
        if inserts:
            jittered = inserts[rng.integers(len(inserts))]
    else:
        jittered[:, :2] += g[:, None] * rng.uniform(-1.3, 1.3, 2) * amplitude
        jittered[:, 2] += g * rng.normal(0, amplitude, n)
    return jittered


def selected_seeds(n, length, sources, rng):
    seeds = []
    for source in sources:
        size = len(source)
        if size == n:
            seeds.append(source.copy())
        elif size == n - 1:
            seeds.extend(insertion_seeds(source, length, 4))
        else:
            seeds.extend(deletion_seeds(source, length, 4))
    seeds.extend(random_grid(n, rng) for _ in range(10))
    return seeds


def numerical_cost(pose, target):
    centered = normalize(pose)
    centered[:, :2] += (target - spans(centered)) / 2
    value, _, _ = objective(centered.ravel(), len(centered), target)
    return value


def run(job):
    n, baseline, sources, rounds, iterations, random_seed = job
    rng = np.random.default_rng(random_seed + n)
    original = baseline
    target = max(baseline - 0.0075, math.sqrt(n))
    beam = []
    best = None
    low = math.inf
    initial = selected_seeds(n, target, sources, rng)
    for r in range(rounds):
        if r < len(initial):
            seed = initial[r]
        elif r % 21 == 0:
            seed = random_grid(n, rng)
        else:
            rank = min(len(beam) - 1, rng.geometric(0.42) - 1)
            amplitude = float(rng.choice((0.05, 0.12, 0.25, 0.47, 0.70)))
            seed = kick(beam[rank][1], rng, amplitude)
        relaxed, violation = settle(seed, target, iterations)
        value = numerical_cost(relaxed, target)
        low = min(value, low)
        if not any(abs(value - item[0]) <= 1e-12 and
                   np.max(np.abs(relaxed - item[1])) <= 0.04 for item in beam):
            beam.append((value, relaxed))
            beam.sort(key=lambda item: item[0])
            del beam[8:]
        if violation > 0.0015:
            continue
        safe = add_clearance(relaxed)
        if safe is None or max(spans(safe)) >= baseline - 5e-8:
            continue
        safe = try_step(normalize(safe), 0.003)
        baseline = max(spans(safe))
        best = safe
        if baseline - target < 0.0007:
            target = max(baseline - 0.0075, math.sqrt(n))
            beam = [(numerical_cost(q, target), q) for _, q in beam]
            beam.sort(key=lambda item: item[0])
    return n, original, baseline, best, low


def pick_sizes(args, sides):
    if args.n:
        return sorted(set(args.n))
    scores = []
    for n in range(args.min_n, args.max_n + 1):
        k = grid_side(n)
        if k*k - n in (0, 1):
            continue
        side = sides.get(n, k)
        previous = sides.get(n - 1, grid_side(n - 1))
        next_side = sides.get(n + 1, grid_side(n + 1))
        order = max(side - previous, (next_side - side) / 2) / math.sqrt(n)
        if order > 0.0005:
            scores.append((order, n))
    scores.sort(reverse=True)
    return [n for _, n in scores[:args.limit]]


def main(args):
    banks = []
    for path in (args.source, *args.additional):
        banks.append({n: normalize(np.asarray(r, dtype=float)) for n, r in groups(path)})
    sides = {n: min(grid_side(n), max(spans(pose))) for n, pose in banks[0].items()}
    sizes = pick_sizes(args, sides)
    jobs = []
    for n in sizes:
        unique = {}
        for bank in banks:
            for m in (n - 1, n, n + 1):
                if m in bank:
                    pose = bank[m]
                    key = (m, round(float(max(spans(pose))), 6))
                    unique.setdefault(key, pose)
        jobs.append((n, sides.get(n, grid_side(n)), list(unique.values()), args.rounds,
                     args.iterations, args.seed))
    results = {}
    with ((WORK / f"{args.label}_trials.csv").open("w", newline="") as log,
          ProcessPoolExecutor(max_workers=args.workers) as pool):
        writer = csv.writer(log, lineterminator="\n")
        writer.writerow(["n", "old_side", "new_side", "best_penalty"])
        pending = [pool.submit(run, job) for job in jobs]
        for complete, future in enumerate(as_completed(pending), 1):
            n, old, new, best, cost = future.result()
            writer.writerow([n, old, new, cost])
            log.flush()
            if best is not None:
                sides[n] = new
                results[n] = best
                with (WORK / f"{args.label}_candidate.csv").open("w", newline="") as file:
                    out = csv.writer(file, lineterminator="\n")
                    out.writerow(HEADER)
                    for m, pose in sorted(results.items()):
                        write_rows(out, m, decimal_rows(pose))
                print(f"{n}: {old:.9f} -> {new:.9f}, geometry score {score(sides):.10f}", flush=True)
            elif complete % 4 == 0 or complete == len(pending):
                print(f"{complete}/{len(pending)} checked, {len(results)} gains", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=ROOT / "submissions" / "submission_7.csv")
    parser.add_argument("--additional", type=Path, nargs="*", default=[])
    parser.add_argument("--n", type=int, nargs="*")
    parser.add_argument("--min-n", default=12, type=int)
    parser.add_argument("--max-n", default=136, type=int)
    parser.add_argument("--limit", default=30, type=int)
    parser.add_argument("--workers", default=2, type=int)
    parser.add_argument("--rounds", default=240, type=int)
    parser.add_argument("--iterations", default=270, type=int)
    parser.add_argument("--seed", default=137817, type=int)
    parser.add_argument("--label", default="basin")
    main(parser.parse_args())
