"""Optimize rectangular components for reuse across square sizes."""

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import csv
import math
from pathlib import Path

from basin_search import kick
from polish import (
    CLEARANCE, HEADER, ROOT, WORK, add_clearance, decimal_rows, grid_side, groups,
    half_extent, normalize, np, score, spans, try_step, write_rows,
)
from pressure_search import objective
from scipy.optimize import minimize


def orientations(placement):
    for reflect_axes in (False, True):
        transposed = placement.copy()
        if reflect_axes:
            transposed[:, [0, 1]] = transposed[:, [1, 0]]
            transposed[:, 2] *= -1
        for x_sign in (-1, 1):
            for y_sign in (-1, 1):
                yield normalize(transposed * np.array([x_sign, y_sign, x_sign*y_sign]))


def expected_gain(sides, w, h, extra, fraction):
    return math.fsum(
        max(0.0, sides.get(n, grid_side(n)) - k - fraction) / math.sqrt(n)
        for k in range(max(w, h), 32)
        for n in range(k*k + 1, min(1000, k*k + extra) + 1)
    )


def extract(banks, sides, max_tiles, limit):
    cap = min(23, max_tiles)
    best = {}
    for bank in banks:
        for donor_n, placement in bank.items():
            if donor_n < 20:
                continue
            for layout in orientations(placement):
                extent = (layout[:, :2] + half_extent(layout[:, 2, None])).T
                for fraction in (0.54, 0.60, 0.66, 0.73, 0.79):
                    indexes = np.clip(np.ceil(extent - fraction - 1e-10).astype(int), 1, cap + 1)
                    counts = np.zeros((cap + 2, cap + 2), dtype=int)
                    np.add.at(counts, tuple(indexes), 1)
                    count = counts.cumsum(axis=0).cumsum(axis=1)
                    w, h = np.where(np.triu(count[:cap+1, :cap+1]) >
                                    np.arange(cap+1)[:, None] * np.arange(cap+1))
                    for x, y in zip(w, h, strict=True):
                        m = count[x, y]
                        if x < 2 or y < 2 or m <= x*y or m > max_tiles:
                            continue
                        retained = layout[(indexes[0] <= x) & (indexes[1] <= y)]
                        fractional = max(spans(retained) - (x, y))
                        d = m - x*y
                        key = (int(x), int(y), int(d))
                        if key not in best or fractional < best[key][0]:
                            best[key] = (float(fractional), donor_n, retained)
    candidates = []
    for key, (old, n, pose) in best.items():
        w, h, extra = key
        target = max(0.460, old - (0.012 if old < .58 else 0.025))
        potential = expected_gain(sides, w, h, extra, target)
        if potential > 0.00015:
            candidates.append((potential, key, old, target, n, pose))
    candidates.sort(key=lambda t: -t[0])
    return candidates[:limit]


def evaluate(pose, dimensions):
    layout = pose.reshape(-1, 3)
    value, gradient, error = objective(pose, len(layout), max(dimensions))
    derivative = gradient.reshape(-1, 3)
    half = half_extent(layout[:, 2])
    c, s = np.cos(layout[:, 2]), np.sin(layout[:, 2])
    extent_prime = (-np.sign(c) * s + np.sign(s) * c) / 2
    axis = int(dimensions[1] < dimensions[0])
    overflow = np.maximum(0, layout[:, axis] + half - dimensions[axis])
    error = max(error, float(overflow.max()))
    value += float(overflow @ overflow)
    derivative[:, axis] += 2 * overflow
    derivative[:, 2] += 2 * overflow * extent_prime
    return value, gradient, error


def fit(pose, dimensions, iterations):
    centered = normalize(pose)
    centered[:, :2] += (dimensions - spans(centered)) / 2
    result = minimize(lambda v: evaluate(v, dimensions)[:2], centered.ravel(),
                      jac=True, method="L-BFGS-B",
                      options={"gtol": 1e-10, "ftol": 1e-16, "maxiter": iterations, "maxls": 30})
    energy, _, error = evaluate(result.x, dimensions)
    return normalize(result.x.reshape(-1, 3)), energy, error


def search(job):
    (_, key, old, target, donor_n, seed), args = job
    dims = np.array(key[:2])
    rng = np.random.default_rng(args.seed + 131 * key[0] + 71 * key[1] + key[2])
    shortest = old
    best = None
    beam = []
    current_target = target
    for r in range(args.rounds):
        if r == 0:
            branch = seed
        elif r % 7 == 0:
            branch = kick(seed, rng, float(rng.choice((0.05, 0.16, 0.28, 0.55))))
        else:
            rank = min(len(beam)-1, rng.geometric(0.52)-1)
            branch = kick(beam[rank][1], rng, float(rng.choice((0.04, 0.09, 0.18, 0.33, 0.52))))
        trial, energy, error = fit(branch, dims + current_target, args.iterations)
        beam.append((energy, trial))
        beam.sort(key=lambda t: t[0])
        del beam[4:]
        if error > 0.003:
            continue
        safe = add_clearance(trial)
        if safe is None:
            continue
        safe = try_step(normalize(safe), 0.004, dimensions=dims)
        fraction = max(spans(safe) - dims)
        if fraction < shortest - 2e-7:
            shortest, best = fraction, safe
        if shortest < current_target + 0.0004:
            break
    return key, old, target, donor_n, shortest, best, beam[0][0]


def assemble(w, h, extra, pose, sizes, result):
    step = 1 + CLEARANCE
    pose = normalize(pose)
    fraction = max(spans(pose) - (w*step, h*step)) + CLEARANCE
    for k in range(max(w, h), 32):
        length = k*step + fraction
        for bonus in range(1, extra + 1):
            n = k*k + bonus
            if n > 1000 or length >= sizes.get(n, grid_side(n)) - 2e-7:
                continue
            filled = list(pose[:w*h + bonus])
            for x in range(k):
                for y in range(k):
                    if y >= h:
                        filled.append((0.5 + x * step, 0.5 + y * step + fraction, 0))
                    elif x >= w:
                        filled.append((0.5 + x * step + fraction, 0.5 + y * step, 0))
            ready = np.asarray(filled)
            length = max(spans(ready))
            if len(ready) == n and length < sizes.get(n, grid_side(n)) - 2e-7:
                result[n] = ready
                sizes[n] = length


def main(args):
    banks = []
    for raw in (args.source, *args.additional):
        banks.append({n: normalize(np.asarray(r, dtype=float)) for n, r in groups(raw)})
    sides = {n: min(grid_side(n), max(spans(pose))) for n, pose in banks[0].items()}
    shortlist = extract(banks, sides, args.max_tiles, args.limit)
    print(f"Selected {len(shortlist)} rectangular components", flush=True)
    results = {}
    with ((WORK / "rectangular_trials.csv").open("w", newline="") as log,
          ProcessPoolExecutor(max_workers=args.workers) as pool):
        reporter = csv.writer(log, lineterminator="\n")
        reporter.writerow(["width", "height", "extra", "donor_n", "initial_fraction",
                           "target_fraction", "returned_fraction", "residual", "merged_score"])
        pending = [pool.submit(search, (candidate, args)) for candidate in shortlist]
        for index, future in enumerate(as_completed(pending), 1):
            key, initial, target, donor, found, pose, residual = future.result()
            old_score = score(sides)
            if pose is not None:
                assemble(*key, pose, sides, results)
            value = score(sides)
            reporter.writerow([*key, donor, initial, target, found, residual, value])
            log.flush()
            if value < old_score:
                with (WORK / "rectangular_candidate.csv").open("w", newline="") as file:
                    writer = csv.writer(file, lineterminator="\n")
                    writer.writerow(HEADER)
                    for n, placement in sorted(results.items()):
                        write_rows(writer, n, decimal_rows(placement))
                print(f"{key}: {initial:.9f} -> {found:.9f}, geometry score {value:.10f}", flush=True)
            elif index % 4 == 0 or index == len(pending):
                print(f"{index}/{len(pending)} checked, {len(results)} gains", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=ROOT / "submissions" / "submission_7.csv")
    parser.add_argument("--additional", type=Path, nargs="*", default=[])
    parser.add_argument("--max-tiles", type=int, default=225)
    parser.add_argument("--limit", type=int, default=25)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--rounds", type=int, default=80)
    parser.add_argument("--iterations", type=int, default=390)
    parser.add_argument("--seed", type=int, default=7619)
    main(parser.parse_args())
