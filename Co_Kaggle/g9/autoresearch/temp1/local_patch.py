"""Insert a tile by repacking a small neighborhood from several lattice phases."""

import argparse
import csv
import math
import warnings

from polish import HEADER, WORK, decimal_rows, groups, half_extent, normalize, np, spans, write_rows
from profile_baselines import SUBMISSION_8
from scipy.optimize import Bounds, LinearConstraint, milp
from scipy.sparse import coo_matrix
from scipy.spatial import cKDTree


MARGIN = 4e-10
PITCH = 1 + 6e-9


def collides(a, b, margin=MARGIN):
    delta = b[:, :2] - a[:, :2]
    angles = np.column_stack((a[:, 2], b[:, 2]))
    c, s = np.cos(angles), np.sin(angles)
    x, y = delta[:, 0, None], delta[:, 1, None]
    extent = 0.5 + half_extent(angles[:, 1] - angles[:, 0]) + margin
    projected = np.maximum(np.abs(c*x + s*y), np.abs(c*y - s*x)).max(axis=1)
    return projected < extent


def vacant(poses, fixed, margin=MARGIN):
    pairs = cKDTree(poses[:, :2]).query_ball_tree(cKDTree(fixed[:, :2]), 1.415)
    i = np.repeat(np.arange(len(poses)), [len(row) for row in pairs])
    j = np.asarray([index for row in pairs for index in row], dtype=int)
    blocked = np.zeros(len(poses), dtype=bool)
    blocked[i[collides(poses[i], fixed[j], margin)]] = True
    return ~blocked


def phases(local, center, length, radius, rng):
    rounded = np.round(local[:, 2], 2)
    angles, count = np.unique(rounded, return_counts=True)
    angles = np.unique(np.r_[0., -np.pi/4, angles[np.argsort(-count)[:4]]])
    i, j = np.mgrid[-5:6, -5:6]
    grid = np.column_stack((i.ravel(), j.ravel())) * PITCH
    for angle in angles:
        c, s = math.cos(angle), math.sin(angle)
        basis = np.array([[c, s], [-s, c]])
        half = float(half_extent(angle))
        origins = [center, *rng.choice(local[:, :2], min(5, len(local)), replace=False)]
        if angle == 0:
            for x in (0.500000001, length - 0.500000001):
                for y in (0.500000001, length - 0.500000001):
                    anchor = np.array([x, y])
                    origins.append(anchor + np.round((center-anchor)/PITCH)*PITCH)
        for origin in origins:
            points = grid @ basis + origin
            safe = ((points >= half).all(axis=1) & (points <= length-half).all(axis=1)
                    & (np.abs(points - center) <= radius).all(axis=1))
            yield np.column_stack((points[safe], np.full(int(np.count_nonzero(safe)), angle)))


def repair(pose, center, radius, length, rng, time_limit):
    inside = (np.abs(pose[:, :2] - center) <= radius).all(axis=1)
    local, fixed = pose[inside], pose[~inside]
    if len(local) < 3 or len(fixed) == 0:
        return None, 0
    candidates = np.vstack([local, *phases(local, center, length, radius, rng)])
    _, indexes = np.unique(np.round(candidates, 7), axis=0, return_index=True)
    candidates = candidates[np.sort(indexes)]
    candidates = candidates[vacant(candidates, fixed)]
    count = len(candidates)
    if count <= len(local):
        return None, count
    pairs = cKDTree(candidates[:, :2]).query_pairs(1.415, output_type="ndarray")
    a, b = pairs.T
    conflict = collides(candidates[a], candidates[b])
    a, b = a[conflict], b[conflict]
    edge = np.arange(len(a))
    matrix = coo_matrix((np.ones(2*len(a)), (np.r_[edge, edge], np.r_[a,b])),
                        shape=(len(a), count)).tocsc()
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", category=RuntimeWarning, message="Unrecognized options.*")
        result = milp(-np.ones(count), integrality=np.ones(count), bounds=Bounds(0, 1),
                      constraints=LinearConstraint(matrix, 0, 1),
                      options={"time_limit": time_limit, "mip_rel_gap": 0.0, "threads": 1})
    if result.x is None or np.count_nonzero(result.x > 0.5) <= len(local):
        return None, count
    selected = candidates[result.x > 0.5][:len(local)+1]
    i, j = cKDTree(selected[:, :2]).query_pairs(1.415, output_type="ndarray").T
    if np.any(collides(selected[i], selected[j])):
        raise ValueError("Solver returned an overlapping patch")
    return np.vstack([fixed, selected]), count


def main(args):
    placements = {n: normalize(np.asarray(r, dtype=float)) for n, r in groups(SUBMISSION_8)}
    with (WORK / "local_patch_trials.csv").open("w", newline="") as log, (
            WORK / "local_patch_candidate.csv").open("w", newline="") as file:
        report = csv.writer(log, lineterminator="\n")
        report.writerow(["n", "old_side", "new_side", "tried_patches", "largest_pool"])
        out = csv.writer(file, lineterminator="\n")
        out.writerow(HEADER)
        for n in sorted(args.n):
            before = max(spans(placements[n])) if n in placements else math.ceil(math.sqrt(n))
            donor = placements.get(n-1)
            if donor is None or max(spans(donor)) >= before - 1e-5:
                continue
            rng = np.random.default_rng(591635 + n)
            target = before - min(0.002, (before - max(spans(donor)))*0.13)
            donor = donor.copy()
            donor[:, :2] *= 1.0 + 1e-8
            donor = normalize(donor)
            donor[:, :2] += (target - spans(donor)) / 2
            spacing, _ = cKDTree(donor[:, :2]).query(donor[:, :2], k=7)
            priority = spacing[:, 1:].mean(axis=1) + rng.uniform(0, 0.08, len(donor))
            centers = []
            for index in np.argsort(-priority):
                center = donor[index,:2]
                if all(np.linalg.norm(center-other) >= 1.6 for other in centers):
                    centers.append(center)
                if len(centers) == args.patches:
                    break
            maximum = 0
            best = None
            after = before
            for k, center in enumerate(centers):
                trial, pool = repair(donor, center, (2.35, 2.85, 3.25)[k % 3], target, rng, args.seconds)
                maximum = max(maximum, pool)
                if trial is not None and max(spans(trial)) < after - 1e-7:
                    after = float(max(spans(trial)))
                    best = trial
            report.writerow([n, before, after, len(centers), maximum])
            log.flush()
            if best is not None:
                write_rows(out, n, decimal_rows(best))
                file.flush()
            print(f"{n} {before:.10f} -> {after:.10f} patches {len(centers)} pool <= {maximum}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--n", nargs="+", type=int, required=True)
    parser.add_argument("--patches", type=int, default=18)
    parser.add_argument("--seconds", type=float, default=0.25)
    main(parser.parse_args())
