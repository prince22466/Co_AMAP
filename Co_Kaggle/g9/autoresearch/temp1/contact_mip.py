"""Reassign ambiguous separating axes in a mixed-integer translation step."""

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import csv
import math
import time
import warnings

from polish import (
    CLEARANCE, HEADER, ROOT, WORK, add_clearance, decimal_rows, grid_side, groups,
    half_extent, normalize, np, pair_geometry, score, spans, try_step, write_rows,
)
from scipy.optimize import Bounds, LinearConstraint, milp
from scipy.sparse import coo_matrix


def reassign(pose, trust, time_limit):
    n = len(pose)
    span = max(spans(pose))
    i, j, _, _, xaxis, yaxis, dot, _, support = pair_geometry(pose, np.sqrt(2) + 2*trust + 1e-6)
    sign = np.where(dot >= 0, 1, -1)
    xaxis *= sign
    yaxis *= sign
    right = np.abs(dot) - support[:, None] - CLEARANCE
    reach = (np.abs(xaxis) + np.abs(yaxis)) * (2*trust)
    rows, cols, coeffs, rhs = [[], [], [], []]
    size_index = 2*n
    variables = [(-trust, trust)] * (2*n) + [(-0.15, 0.02)]

    def row(terms, bound):
        index = len(rhs)
        rhs.append(bound)
        for column, value in terms:
            rows.append(index)
            cols.append(column)
            coeffs.append(value)

    for pair in range(len(i)):
        if np.max(right[pair] - reach[pair]) >= 0:
            continue
        ai, bj = int(i[pair]), int(j[pair])
        choices = np.flatnonzero(right[pair] + reach[pair] >= 0)
        if len(choices) == 0:
            return None, 0, "fixed search box excludes a separating axis"
        distinct = {}
        for axis in choices:
            key = (round(float(xaxis[pair, axis]), 10), round(float(yaxis[pair, axis]), 10))
            if key not in distinct or right[pair, distinct[key]] < right[pair, axis]:
                distinct[key] = axis
        use_binary = len(distinct) > 1
        switches = []
        for axis in distinct.values():
            px, py = float(xaxis[pair, axis]), float(yaxis[pair, axis])
            terms = [(ai, px), (bj, -px), (n+ai, py), (n+bj, -py)]
            bound = right[pair, axis]
            if use_binary:
                big_m = float(reach[pair, axis] - bound + 2e-8)
                switch = len(variables)
                variables.append((0.0, 1.0))
                switches.append(switch)
                terms.append((switch, big_m))
                bound += big_m
            row(terms, bound)
        if switches:
            row([(column, -1) for column in switches], -1)
    half = half_extent(pose[:, 2])
    for axis in (0, 1):
        for a in range(n):
            column = axis*n + a
            coord = pose[a, axis]
            row([(column, -1)], coord - half[a])
            row([(column, 1), (size_index, -1)], span - coord - half[a])

    matrix = coo_matrix((coeffs, (rows, cols)), shape=(len(rhs), len(variables))).tocsc()
    objective = np.zeros(len(variables))
    objective[size_index] = 1
    integrality = np.r_[np.zeros(size_index + 1), np.ones(len(variables)-size_index-1)]
    lower, upper = np.asarray(variables).T
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message="Unrecognized options.*")
        solution = milp(objective, integrality=integrality, bounds=Bounds(lower, upper),
                        constraints=LinearConstraint(matrix, -np.inf, rhs),
                        options={"time_limit": time_limit, "mip_rel_gap": 1e-4, "threads": 1})
    if solution.x is None:
        return None, int(integrality.sum()), solution.message
    positions = pose.copy()
    positions[:, :2] += solution.x[:size_index].reshape(2, n).T
    return normalize(positions), int(integrality.sum()), solution.message


def solve(job):
    n, baseline, seeds, seconds = job
    best_side = baseline
    best = None
    stats = []
    start = time.perf_counter()
    for source, pose in seeds:
        for trust in (0.055, 0.13, 0.255):
            if time.perf_counter() - start > 10 * seconds:
                break
            trial, binaries, status = reassign(normalize(pose), trust, seconds)
            stats.append((source, trust, binaries, status[:110]))
            if trial is None:
                continue
            safe = add_clearance(trial)
            if safe is None:
                continue
            trial = try_step(normalize(safe), 0.005)
            length = max(spans(trial))
            if length < best_side - 1e-7:
                best_side, best = length, trial
    return n, baseline, best_side, best, stats


def main(args):
    paths = (ROOT / "submissions" / "submission_7.csv", ROOT / "submissions" / "submission_6.csv")
    banks = [{n: np.asarray(r, dtype=float) for n, r in groups(path)} for path in paths]
    sides = {n: min(grid_side(n), max(spans(pose))) for n, pose in banks[0].items()}
    with (WORK / "quick_targets.csv").open(newline="", encoding="utf-8") as file:
        sizes = [int(row["n"]) for row in csv.DictReader(file)]
    jobs = []
    for n in sizes:
        if not args.min_n <= n <= args.max_n or n not in sides:
            continue
        unique = {}
        for source, bank in enumerate(banks):
            if n in bank:
                unique.setdefault(round(float(max(spans(bank[n]))), 6), (source, bank[n]))
        jobs.append((n, sides[n], list(unique.values()), args.seconds))
        if len(jobs) == args.limit:
            break
    changed = {}
    with ((WORK / "contact_mip_trials.csv").open("w", newline="") as log,
          ProcessPoolExecutor(max_workers=args.workers) as pool):
        reporter = csv.writer(log, lineterminator="\n")
        reporter.writerow(["n", "old_side", "new_side", "solver_calls"])
        futures = [pool.submit(solve, item) for item in jobs]
        for done, future in enumerate(as_completed(futures), 1):
            n, before, after, pose, stats = future.result()
            reporter.writerow([n, before, after, stats])
            log.flush()
            if pose is not None:
                sides[n] = after
                changed[n] = pose
                with (WORK / "contact_mip_candidate.csv").open("w", newline="") as file:
                    writer = csv.writer(file, lineterminator="\n")
                    writer.writerow(HEADER)
                    for m, layout in sorted(changed.items()):
                        write_rows(writer, m, decimal_rows(layout))
                print(f"{n}: {before:.9f} -> {after:.9f}, geometry score {score(sides):.10f}", flush=True)
            if done % 4 == 0 or done == len(futures):
                print(f"{done}/{len(futures)} checked, {len(changed)} gains", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--min-n", default=150, type=int)
    parser.add_argument("--max-n", default=700, type=int)
    parser.add_argument("--limit", default=16, type=int)
    parser.add_argument("--seconds", default=5.0, type=float)
    parser.add_argument("--workers", default=2, type=int)
    main(parser.parse_args())
