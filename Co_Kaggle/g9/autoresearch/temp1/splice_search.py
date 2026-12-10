"""Shorten a dense layout by removing interior strips and joining both sides."""

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import csv
import math
from pathlib import Path

from pressure_search import insertion_seeds, objective, recenter, settle
from polish import (
    HEADER, ROOT, WORK, add_clearance, decimal_rows, grid_side, groups, normalize,
    np, pair_geometry, score, spans, try_step, write_rows,
)


def cuts_on_axis(values, drop, length, spare):
    sites = np.linspace(0.01, length - drop - 0.01, int((length - drop) * 3) + 1)
    phases = np.round(np.mod(values, 1), 2)
    observed, count = np.unique(phases, return_counts=True)
    recurring = (observed[np.argsort(-count)[:3]] + 0.5) % 1
    extended = np.concatenate([np.arange(int(length - drop) + 1) + phase for phase in recurring])
    sites = np.unique(np.r_[sites, extended[(extended >= 0) & (extended <= length - drop)]])
    desired = values[None, :] < sites[:, None]
    moved = values[None, :] >= sites[:, None] + drop + spare
    active = desired | moved
    return active, moved


def remove_most_conflicted(pose, n):
    active = pose.copy()
    while len(active) > n:
        i, j, _, _, _, _, dot, _, support = pair_geometry(active, 1.5)
        violation = np.maximum(0, support - np.max(np.abs(dot), axis=1))
        responsibility = np.zeros(len(active))
        np.add.at(responsibility, i, violation)
        np.add.at(responsibility, j, violation)
        farthest = np.abs(active[:, :2] - np.mean(active[:, :2], axis=0)).max(axis=1)
        drop = np.argmax(responsibility + farthest * 2e-6)
        active = np.delete(active, drop, axis=0)
    return active


def seeds(n, pose, amount, target, rng, sample):
    length = max(spans(pose))
    for spare in (0.0, -0.07, 0.06):
        x_active, x_moved = cuts_on_axis(pose[:, 0], amount, length, spare)
        y_active, y_moved = cuts_on_axis(pose[:, 1], amount, length, spare)
        counts = x_active.astype(np.int16) @ y_active.astype(np.int16).T
        x_ranks, y_ranks = np.where((counts >= n - 1) & (counts <= n + 4))
        if not len(x_ranks):
            continue
        picked = rng.permutation(len(x_ranks))[:sample]
        for rank in picked:
            i, j = x_ranks[rank], y_ranks[rank]
            use = x_active[i] & y_active[j]
            joined = pose[use].copy()
            joined[:, 0] -= amount * x_moved[i, use]
            joined[:, 1] -= amount * y_moved[j, use]
            if len(joined) >= n:
                yield remove_most_conflicted(joined, n)
            else:
                yield from insertion_seeds(joined, target, 1)


def run(job):
    n, baseline, donors, seed_number, candidates, sample, iterations = job
    rng = np.random.default_rng(seed_number + n)
    best_side = baseline
    best = None
    winner = None
    evaluated = 0
    ready = []
    for m, amount, pose in donors:
        for seed in seeds(n, pose, amount, baseline - 0.002, rng, sample):
            evaluated += 1
            centered = recenter(seed, baseline - 0.002)
            cost, _, worst = objective(centered.ravel(), n, baseline - 0.002)
            ready.append((cost, worst, m, amount, seed))
    ready.sort(key=lambda t: (t[0], t[1]))
    used = []
    residual = math.inf
    for cost, worst, m, amount, seed in ready:
        if any(abs(cost - old) < 1e-10 for old in used):
            continue
        used.append(cost)
        target = max(best_side - 0.002, math.sqrt(n))
        layout, violation = settle(seed, target, iterations)
        residual = min(residual, violation)
        if violation < 0.003:
            safe = add_clearance(layout)
            if safe is not None:
                safe = try_step(normalize(safe), 0.005)
                length = max(spans(safe))
                if length < best_side - 1e-7:
                    best_side, best, winner = length, safe, m
        if len(used) >= candidates:
            break
    return n, baseline, best_side, best, winner, evaluated, len(used), residual


def main(args):
    packed = {n: normalize(np.asarray(r, dtype=float)) for n, r in groups(args.source)}
    side = {n: min(grid_side(n), max(spans(q))) for n, q in packed.items()}
    shortlist = []
    for n in range(args.min_n, args.max_n + 1):
        k = math.isqrt(n)
        if k*k == n:
            continue
        baseline = side.get(n, grid_side(n))
        donors = []
        if baseline > k + 0.79 and n not in packed:
            # Grid fallback near the top of a band has little tolerance for an interior join.
            continue
        for j in range(k + 1, 32):
            m = n + j*j - k*k
            if m in packed and side[m] - (j - k) < baseline - 0.002:
                donors.append((m, j - k, packed[m]))
        if donors:
            leeway = (baseline - min(side[m] - d for m, d, _ in donors)) / math.sqrt(n)
            shortlist.append((leeway, n, baseline, donors))
    shortlist.sort(reverse=True)
    shortlist = shortlist[:args.limit]
    new = {}
    with ((WORK / f"{args.label}_trials.csv").open("w", newline="") as log,
          ProcessPoolExecutor(max_workers=args.workers) as pool):
        reporter = csv.writer(log, lineterminator="\n")
        reporter.writerow(["n", "old_side", "new_side", "donor_n", "seed_count",
                           "solved_count", "least_residual"])
        pending = [
            pool.submit(run, (n, original, donors, args.seed, args.candidates, args.sample,
                              args.iterations))
            for _, n, original, donors in shortlist
        ]
        for i, future in enumerate(as_completed(pending), 1):
            n, original, length, best, donor, seed_count, solved, residual = future.result()
            reporter.writerow([n, original, length, donor, seed_count, solved, residual])
            log.flush()
            if best is not None:
                new[n] = best
                side[n] = length
                with (WORK / f"{args.label}_candidate.csv").open("w", newline="") as file:
                    writer = csv.writer(file, lineterminator="\n")
                    writer.writerow(HEADER)
                    for m, layout in sorted(new.items()):
                        write_rows(writer, m, decimal_rows(layout))
                print(f"{n}: donor {donor}, {original:.9f} -> {length:.9f}, "
                      f"geometry score {score(side):.10f}", flush=True)
            if i % 8 == 0 or i == len(pending):
                print(f"{i}/{len(pending)} checked, {len(new)} gains", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=ROOT / "submissions" / "submission_7.csv")
    parser.add_argument("--min-n", default=48, type=int)
    parser.add_argument("--max-n", default=430, type=int)
    parser.add_argument("--limit", default=45, type=int)
    parser.add_argument("--workers", default=2, type=int)
    parser.add_argument("--candidates", default=16, type=int)
    parser.add_argument("--sample", default=45, type=int)
    parser.add_argument("--iterations", default=750, type=int)
    parser.add_argument("--seed", default=9937, type=int)
    parser.add_argument("--label", default="splice")
    main(parser.parse_args())
