"""Tighten known packings using separating-axis constraints and linear programs."""

import argparse
from concurrent.futures import ProcessPoolExecutor
import csv
import json
import math
import os
from pathlib import Path
import sys
import warnings

from profile_baselines import HEADER, ROOT, WORK, grid_side, groups, score


sys.path.insert(0, str(WORK / "packages"))
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["OMP_NUM_THREADS"] = "1"
import numpy as np
from scipy.optimize import OptimizeWarning, linprog
from scipy.sparse import coo_matrix
from scipy.spatial import cKDTree


CLEARANCE = 2.5e-8
GAIN_FLOOR = 5e-9
TRUST_XY = 0.065


def half_extent(angles):
    return (np.abs(np.cos(angles)) + np.abs(np.sin(angles))) / 2


def spans(placement):
    half = half_extent(placement[:, 2, None])
    return (placement[:, :2] + half).max(axis=0) - (placement[:, :2] - half).min(axis=0)


def normalize(placement):
    normalized = placement.copy()
    normalized[:, 2] = (normalized[:, 2] + np.pi / 4) % (np.pi / 2) - np.pi / 4
    half = half_extent(normalized[:, 2, None])
    normalized[:, :2] -= (normalized[:, :2] - half).min(axis=0)
    return normalized


def pair_geometry(placement, radius):
    pairs = cKDTree(placement[:, :2]).query_pairs(radius, p=np.inf, output_type="ndarray")
    i, j = pairs.T
    a = placement[:, 2]
    c, s = np.cos(a), np.sin(a)
    dx, dy = (placement[j, :2] - placement[i, :2]).T
    axis_x = np.column_stack((c[i], -s[i], c[j], -s[j]))
    axis_y = np.column_stack((s[i], c[i], s[j], c[j]))
    dot = axis_x * dx[:, None] + axis_y * dy[:, None]
    relative = a[j] - a[i]
    support = (1 + np.abs(np.cos(relative)) + np.abs(np.sin(relative))) / 2
    return i, j, dx, dy, axis_x, axis_y, dot, relative, support


def add_clearance(placement):
    """Choose one uniform center dilation to meet the requested pair gap."""
    i, j, _, _, _, _, dot, _, support = pair_geometry(placement, 1.45)
    if not len(i):
        return placement
    strongest = np.max(np.abs(dot), axis=1)
    if np.min(strongest) < 0.5:
        return None
    scale = max(1.0, np.max((support + CLEARANCE) / strongest))
    if scale > 1.004:
        return None
    result = placement.copy()
    result[:, :2] *= scale
    return result


def linear_step(placement, angle_trust, rng=None, dimensions=(0, 0), time_limit=3.0):
    n = len(placement)
    x, y, angle = placement.T
    left = np.arange(n)
    side_index = 3 * n
    side = max(spans(placement) - dimensions)
    half = half_extent(angle)
    half_prime = (np.sign(np.sin(angle)) * np.cos(angle) - np.sin(angle)) / 2
    i, j, dx, dy, ax, ay, dot, relative, support = pair_geometry(
        placement, np.sqrt(2) + 2 * TRUST_XY + 1e-6
    )
    rank = np.abs(dot) - support[:, None]
    if rng is not None:
        rank += rng.uniform(0, 0.035, rank.shape)
    choice = np.argmax(rank, axis=1)
    row = np.arange(len(i))
    direction = np.where(dot[row, choice] >= 0, 1.0, -1.0)
    ax = ax[row, choice] * direction
    ay = ay[row, choice] * direction
    projection = dx * ax + dy * ay
    projection_prime = -dx * ay + dy * ax

    rhs = []
    matrix_rows, matrix_cols, matrix_values = [], [], []

    def constraints(bound, columns, coefficients):
        start = sum(len(part) for part in rhs)
        indexes = np.arange(start, start + len(bound))
        rhs.append(bound)
        for column, coefficient in zip(columns, coefficients, strict=True):
            matrix_rows.append(indexes)
            matrix_cols.append(np.broadcast_to(column, indexes.shape))
            matrix_values.append(np.broadcast_to(coefficient, indexes.shape))

    cosine, sine = np.cos(relative), np.sin(relative)
    for sign_cosine in (-1, 1):
        for sign_sine in (-1, 1):
            near = ((sign_cosine * cosine >= -2 * angle_trust)
                    & (sign_sine * sine >= -2 * angle_trust))
            ii, jj = i[near], j[near]
            cos_near, sin_near = cosine[near], sine[near]
            support_branch = (1 + sign_cosine * cos_near + sign_sine * sin_near) / 2
            support_prime = (-sign_cosine * sin_near + sign_sine * cos_near) / 2
            grad_i = (choice[near] < 2) * projection_prime[near] + support_prime
            grad_j = (choice[near] >= 2) * projection_prime[near] - support_prime
            constraints(
                projection[near] - support_branch - CLEARANCE,
                (ii, jj, n + ii, n + jj, 2 * n + ii, 2 * n + jj),
                (ax[near], -ax[near], ay[near], -ay[near], -grad_i, -grad_j),
            )

    for axis, coord in enumerate((x, y)):
        columns = left + axis * n
        constraints(coord - half, (columns, 2 * n + left), (-1, half_prime))
        constraints(dimensions[axis] + side - coord - half, (columns, 2 * n + left, side_index),
                    (1, half_prime, -1))

    b = np.concatenate(rhs)
    matrix = coo_matrix(
        (np.concatenate(matrix_values), (np.concatenate(matrix_rows), np.concatenate(matrix_cols))),
        shape=(len(b), 3 * n + 1),
    ).tocsc()
    matrix.eliminate_zeros()
    cost = np.zeros(3 * n + 1)
    cost[-1] = 1
    angle_limits = np.minimum(angle_trust, np.abs(angle) / 2)
    limits = ([(-TRUST_XY, TRUST_XY)] * (2 * n)
              + [(-limit, limit) for limit in angle_limits] + [(-0.15, 0.04)])
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", category=OptimizeWarning, message="Unrecognized options.*")
        solution = linprog(cost, A_ub=matrix, b_ub=b, bounds=limits, method="highs-ds",
                           options={"primal_feasibility_tolerance": 1e-9, "threads": 1,
                                    "time_limit": time_limit})
    if solution.success:
        return solution.x[:-1].reshape(3, n).T
    return None


def try_step(placement, angle_trust, rng=None, dimensions=(0, 0)):
    delta = linear_step(placement, angle_trust, rng, dimensions)
    if delta is None:
        return placement
    best_side = max(spans(placement) - dimensions)
    best = placement
    for fraction in (1, 0.5, 0.25, 0.125):
        trial = add_clearance(normalize(placement + fraction * delta))
        if trial is None:
            continue
        length = max(spans(trial) - dimensions)
        if length < best_side - GAIN_FLOOR:
            best_side, best = length, trial
        if fraction == 1 and best is trial and angle_trust == 0:
            break
    return best


def polish(job):
    n, original, rounds = job
    initial = np.asarray(original, dtype=float)
    original_side = min(grid_side(n), max(spans(initial)))
    current = add_clearance(normalize(initial))
    if current is None:
        return n, original_side, original_side, original_side, None
    aligned = try_step(normalize(current), 0)
    fixed_side = min(original_side, max(spans(aligned)))
    best = aligned
    rng = np.random.default_rng(n)
    for index in range(rounds):
        trust = (0.008, 0.004, 0.002, 0.001)[min(index, 3)]
        trial = try_step(normalize(best), trust)
        if max(spans(trial)) >= max(spans(best)) - GAIN_FLOOR:
            trial = try_step(normalize(best), trust, rng)
        if max(spans(trial)) < max(spans(best)) - GAIN_FLOOR:
            best = trial
    new_side = max(spans(best))
    if new_side >= original_side - GAIN_FLOOR:
        return n, original_side, fixed_side, original_side, None
    return n, original_side, fixed_side, new_side, best


def write_rows(writer, n, rows):
    start = n * (n - 1) // 2
    writer.writerows((start + j, n, j, *row) for j, row in enumerate(rows))


def decimal_rows(placement):
    return (tuple(f"{value:.15f}" for value in row) for row in placement)


def main(source, rounds, workers):
    originals = dict(groups(source))
    output = WORK / "polished.csv"
    stats = WORK / "polish_trials.csv"
    jobs = ((n, original, rounds) for n, original in originals.items())
    fixed, final, baseline = {}, {}, {}
    with (output.open("w", newline="") as file, stats.open("w", newline="") as report,
          ProcessPoolExecutor(max_workers=workers) as pool):
        writer = csv.writer(file, lineterminator="\n")
        writer.writerow(HEADER)
        results = csv.writer(report, lineterminator="\n")
        results.writerow(["n", "original_side", "fixed_side", "polished_side"])
        for completed, (n, original, locked, new, best) in enumerate(pool.map(polish, jobs), 1):
            baseline[n], fixed[n], final[n] = original, locked, new
            write_rows(writer, n, originals[n] if best is None else decimal_rows(best))
            results.writerow([n, original, locked, new])
            if completed % 50 == 0 or completed == len(originals):
                file.flush()
                report.flush()
                print(f"{completed:3}/{len(originals)}  "
                      f"improvement={math.fsum((baseline[i]-final[i])/math.sqrt(i) for i in final):.9f}",
                      flush=True)
    print(json.dumps({"baseline": score(baseline), "fixed_angles": score(fixed),
                      "polished": score(final),
                      "improved": int(sum(final[n] < baseline[n] for n in final))}))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=ROOT / "submissions" / "submission_7.csv")
    parser.add_argument("--rounds", default=3, type=int)
    parser.add_argument("--workers", default=3, type=int)
    args = parser.parse_args()
    main(args.source, args.rounds, args.workers)
