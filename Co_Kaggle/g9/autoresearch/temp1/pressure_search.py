"""Explore changed contact networks by inserting, deleting, and moving tiles."""

import argparse
from concurrent.futures import ProcessPoolExecutor
import csv
import ctypes
import json
import math
from pathlib import Path

from polish import (
    CLEARANCE, HEADER, ROOT, WORK, add_clearance, decimal_rows, grid_side, groups,
    half_extent, normalize, np, pair_geometry, score, spans, try_step, write_rows,
)
from scipy.optimize import minimize
from scipy.spatial import cKDTree


_engine = None


def engine():
    global _engine
    if _engine is None:
        library = ctypes.CDLL(str(WORK / "pressure.dll"))
        pointer = ctypes.POINTER(ctypes.c_double)
        _engine = library.packing_energy
        _engine.argtypes = [pointer, ctypes.c_int, ctypes.c_double,
                             ctypes.c_double, pointer, pointer]
        _engine.restype = ctypes.c_double
    return _engine


def objective(pose, n, length, clearance=CLEARANCE):
    p = ctypes.POINTER(ctypes.c_double)
    gradient = np.empty_like(pose)
    worst = ctypes.c_double()
    value = engine()(pose.ctypes.data_as(p), n, length, clearance,
                     gradient.ctypes.data_as(p), ctypes.byref(worst))
    return value, gradient, worst.value


def recenter(placement, length):
    pose = normalize(placement)
    pose[:, :2] += (length - spans(pose)) / 2
    return pose


def settle(seed, length, iterations, clearance=CLEARANCE):
    n = len(seed)
    original = recenter(seed, length)
    result = minimize(lambda v: objective(v, n, length, clearance)[:2], original.ravel(),
                      method="L-BFGS-B", jac=True,
                      options={"gtol": 1e-10, "ftol": 1e-16, "maxiter": iterations, "maxls": 30})
    _, _, worst = objective(result.x, n, length, clearance)
    return normalize(result.x.reshape(n, 3)), worst


def boundary_angles(placement):
    values, counts = np.unique(np.round(placement[:, 2], 2), return_counts=True)
    return np.unique(np.r_[0.0, values[np.argsort(-counts)[:4]], -np.pi / 4])


def insertion_seeds(placement, length, attempts):
    if attempts == 0:
        return []
    length = max(length, max(spans(placement)))
    pose = recenter(placement, length)
    tree = cKDTree(pose[:, :2])
    coords = np.linspace(0.5, length - 0.5, 1 + math.ceil((length - 1) * 4))
    grid = np.stack(np.meshgrid(coords, coords), axis=-1).reshape(-1, 2)
    candidates = []
    for angle in boundary_angles(pose):
        half = half_extent(angle)
        locations = grid[(grid >= half - 1e-9).all(axis=1)
                         & (grid <= length - half + 1e-9).all(axis=1)]
        if not len(locations):
            continue
        k = min(9, len(pose))
        _, index = tree.query(locations, k=k)
        neighbors = pose[index]
        dx, dy = np.moveaxis(neighbors[..., :2] - locations[:, None], -1, 0)
        phi = neighbors[..., 2]
        c, s = np.cos(phi), np.sin(phi)
        ca, sa = np.cos(angle), np.sin(angle)
        support = (1 + np.abs(np.cos(phi - angle)) + np.abs(np.sin(phi - angle))) / 2
        strongest = np.maximum.reduce(
            [np.abs(dx*ca + dy*sa), np.abs(-dx*sa + dy*ca),
             np.abs(dx*c + dy*s), np.abs(-dx*s + dy*c)]
        )
        cost = np.sum(np.square(np.maximum(support - strongest, 0.0)), axis=1)
        for j in np.argsort(cost, kind="stable")[:max(40, attempts * 20)]:
            candidates.append((float(cost[j]), float(locations[j, 0]), float(locations[j, 1]), angle))
    seeds = []
    selected = []
    for cost, x, y, angle in sorted(candidates):
        if any((x - px)**2 + (y - py)**2 < 1.25**2 for px, py in selected):
            continue
        seeds.append(np.vstack((pose, [x, y, angle])))
        selected.append((x, y))
        if len(seeds) >= attempts:
            break
    return seeds


def deletion_seeds(placement, length, attempts):
    shifted = recenter(placement, length)
    i, j, _, _, _, _, dot, _, support = pair_geometry(shifted, 1.55)
    residue = np.maximum(0, support - np.max(np.abs(dot), axis=1))
    wall = np.maximum(0, np.abs(shifted[:, :2] - length / 2)
                      + half_extent(shifted[:, 2, None]) - length / 2)
    stress = np.sum(wall, axis=1) + 0.02 * np.abs(np.sin(2 * shifted[:, 2]))
    np.add.at(stress, i, residue)
    np.add.at(stress, j, residue)
    seeds, selected = [], []
    for index in np.argsort(-stress):
        if any(np.linalg.norm(shifted[index, :2] - shifted[p, :2]) < 1.5 for p in selected):
            continue
        selected.append(index)
        seeds.append(np.delete(placement, index, axis=0))
        if len(seeds) >= attempts:
            break
    return seeds


def search(job):
    n, baseline, neighbors, attempts, iterations, random_seed = job
    rng = np.random.default_rng(random_seed)
    best_side = grid_side(n) if baseline is None else min(grid_side(n), max(spans(baseline)))
    initial_side = best_side
    seed_work = []
    if n - 1 in neighbors:
        seed_work.extend(("insert", s) for s in insertion_seeds(neighbors[n-1], best_side, attempts))
    if n + 1 in neighbors:
        seed_work.extend(("delete", s) for s in deletion_seeds(neighbors[n+1], best_side, attempts))
    if baseline is not None:
        for j in range(attempts):
            sigma = (0.008, 0.02, 0.04, 0.08)[j % 4]
            perturb = rng.normal(0, sigma, baseline.shape)
            perturb[:, 2] *= 0.65
            seed_work.append(("jitter", baseline + perturb))
    best = None
    method = ""
    lowest_residual = math.inf
    for route, seed in seed_work:
        if route == "insert":
            target = max(best_side - 0.02, math.sqrt(n))
        else:
            target = max(best_side - 0.0025, math.sqrt(n))
        placement, worst = settle(seed, target, iterations)
        lowest_residual = min(lowest_residual, worst)
        if worst > 0.004:
            continue
        trial = add_clearance(placement)
        if trial is None:
            continue
        trial = try_step(normalize(trial), 0.004)
        length = max(spans(trial))
        if length < best_side - 5e-8:
            best_side, best, method = length, trial, route
            for subtract in (0.015, 0.004, 0.0007):
                compressed, worst = settle(best, max(best_side - subtract, math.sqrt(n)), iterations)
                if worst < 0.002:
                    safe = add_clearance(compressed)
                    if safe is not None and max(spans(safe)) < best_side - 5e-8:
                        best_side, best = max(spans(safe)), safe
    return n, initial_side, best_side, best, method, lowest_residual, len(seed_work)


def main(args):
    known = {}
    for candidate in (args.source, *args.additional):
        for n, rows in groups(candidate):
            placement = normalize(np.asarray(rows, dtype=float))
            if max(spans(placement)) < min(grid_side(n) - 1e-9,
                                           max(spans(known[n])) if n in known else math.inf):
                known[n] = placement
    sides = {n: max(spans(a)) for n, a in known.items()}
    priority = sorted(
        (n for n in range(args.min_n, args.max_n + 1)
         if grid_side(n)**2 != n and (n in known or n - 1 in known or n + 1 in known)),
        key=lambda n: (
            n in known and n-1 not in known and n+1 not in known,
            -max(sides.get(n, grid_side(n)) - sides.get(n-1, grid_side(n)),
                 sides.get(n+1, grid_side(n+1)) - sides.get(n, grid_side(n))) / math.sqrt(n),
            n,
        ),
    )[:args.limit]
    jobs = ((n, known.get(n), {m: known[m] for m in (n-1, n+1) if m in known},
             args.attempts, args.iterations, args.seed + n) for n in priority)
    results = {}
    with ((WORK / f"{args.label}_trials.csv").open("w", newline="") as log,
          ProcessPoolExecutor(max_workers=args.workers) as pool):
        writer = csv.writer(log, lineterminator="\n")
        writer.writerow(["n", "old_side", "new_side", "method", "best_residual", "attempts"])
        for index, (n, old, new, best, method, residual, trials) in enumerate(pool.map(search, jobs), 1):
            writer.writerow([n, old, new, method, residual, trials])
            if best is not None:
                results[n] = best
                sides[n] = new
                with (WORK / f"{args.label}_candidate.csv").open("w", newline="") as file:
                    candidates = csv.writer(file, lineterminator="\n")
                    candidates.writerow(HEADER)
                    for n_saved, pose in sorted(results.items()):
                        write_rows(candidates, n_saved, decimal_rows(pose))
                print(f"{n}: {old:.9f} -> {new:.9f}, {method}, predicted score {score(sides):.10f}", flush=True)
            if index % 20 == 0 or index == len(priority):
                log.flush()
                print(f"{index}/{len(priority)} checked, {len(results)} gains", flush=True)
    print(json.dumps({"score": score(sides), "improved": len(results)}))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=ROOT / "submissions" / "submission_7.csv")
    parser.add_argument("--additional", type=Path, nargs="*", default=[])
    parser.add_argument("--min-n", default=20, type=int)
    parser.add_argument("--max-n", default=400, type=int)
    parser.add_argument("--limit", default=120, type=int)
    parser.add_argument("--workers", default=2, type=int)
    parser.add_argument("--attempts", default=3, type=int)
    parser.add_argument("--iterations", default=550, type=int)
    parser.add_argument("--seed", default=10573, type=int)
    parser.add_argument("--label", default="pressure")
    main(parser.parse_args())
