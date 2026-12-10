"""Search fitted positions at the closest cavities of a complete-minus-one layout."""

import argparse
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor, as_completed
import csv
from itertools import combinations
import math
from pathlib import Path
import warnings

import numpy as np
from scipy.optimize import Bounds, LinearConstraint, milp
from scipy.sparse import coo_matrix
from scipy.spatial import cKDTree

from local_patch import MARGIN, collides, phases, vacant
from autoresearch.common.geometry import groups
from autoresearch.common.polish import decimal_rows, half_extent, spans
from autoresearch.temp2.search_gpu import recenter, save_candidates


def wall_sites(local, center):
    q = local[np.argsort(np.linalg.norm(local[:, :2] - center, axis=1))[:16]]
    values, counts = np.unique(np.round(local[:, 2], 3), return_counts=True)
    angles = np.unique(np.r_[0.0, values[np.argsort(-counts)[:4]], -np.pi / 4])
    tangent_slide = np.array([-0.58, -0.29, -0.12, 0, 0.12, 0.29, 0.58])
    for angle in angles:
        directions = angle + np.arange(4) * np.pi / 2
        for tile in q:
            axes = np.r_[directions, tile[2] + np.arange(4) * np.pi / 2]
            normals = np.column_stack((np.cos(axes), np.sin(axes)))
            tangents = normals[:, [1, 0]] * (-1, 1)
            different = angle - axes
            support = half_extent(different) + half_extent(tile[2] - axes) + 2 * MARGIN
            anchors = tile[:2] + support[:, None] * normals
            xy = (anchors[:, None, :] + tangent_slide[None, :, None] * tangents[:, None, :]).reshape(-1, 2)
            yield np.column_stack((xy, np.full(len(xy), angle)))


def clique_rows(pose):
    for phase in ((0, 0), (0.28, 0.28), (0, 0.28), (0.28, 0)):
        points = np.floor((pose[:, :2] + phase) / 0.60).astype(int)
        _, labels, count = np.unique(points, axis=0, return_inverse=True, return_counts=True)
        for i in np.flatnonzero(count >= 3):
            yield np.flatnonzero(labels == i)


def compatible_pair(candidates, proposed):
    for index, first in enumerate(proposed[:-1]):
        others = candidates[proposed[index + 1:]]
        compatible = np.flatnonzero(~collides(np.broadcast_to(candidates[first], others.shape), others))
        if len(compatible):
            return candidates[first], others[compatible[0]]
    return None


def compatible_four(candidates, indexes):
    pose = candidates[indexes]
    if len(pose) < 4:
        return None
    i, j = cKDTree(pose[:, :2]).query_pairs(1.415, output_type="ndarray").T
    masks = [(1 << len(pose)) - (1 << (a + 1)) for a in range(len(pose))]
    conflicts = collides(pose[i], pose[j])
    for a, b in zip(i[conflicts], j[conflicts], strict=True):
        masks[a] &= ~(1 << int(b))
    for a, successors in enumerate(masks):
        remaining = successors
        while remaining:
            b = (remaining & -remaining).bit_length() - 1
            remaining &= remaining - 1
            if remaining.bit_count() < 2:
                break
            middle = successors & masks[b]
            while middle:
                c = (middle & -middle).bit_length() - 1
                middle &= middle - 1
                d = middle & masks[c]
                if d:
                    return pose[[a, b, c, (d & -d).bit_length() - 1]]
    return None


def direct_exchange(candidates, local, max_exchange):
    neighbors = cKDTree(candidates[:, :2]).query_ball_tree(cKDTree(local[:, :2]), 1.415)
    i = np.repeat(np.arange(len(candidates)), [len(row) for row in neighbors])
    j = np.array([v for row in neighbors for v in row], dtype=int)
    overlap = collides(candidates[i], local[j])
    i, j = i[overlap], j[overlap]
    count = np.bincount(i, minlength=len(candidates))
    free = np.flatnonzero(count == 0)
    if len(free):
        return np.vstack((local, candidates[free[0]])), "direct"
    by_removed = defaultdict(list)
    for offered, removed in zip(i, j, strict=True):
        if count[offered] == 1:
            by_removed[removed].append(offered)
    for removed, proposed in by_removed.items():
        pair = compatible_pair(candidates, proposed)
        if pair is not None:
            return np.vstack((np.delete(local, removed, axis=0), *pair)), "single_swap"

    by_two_removed = defaultdict(list)
    interested = count[i] == 2
    offered = i[interested].reshape(-1, 2)
    removed_pairs = np.sort(j[interested].reshape(-1, 2), axis=1)
    for (a, b), (first, _) in zip(removed_pairs, offered, strict=True):
        by_two_removed[a, b].append(first)
    for (a, b), proposed in by_two_removed.items():
        replacements = np.array([*proposed, *by_removed[a], *by_removed[b]])
        others = candidates[replacements]
        for first in proposed:
            compatible = ~collides(np.broadcast_to(candidates[first], others.shape), others)
            pair = compatible_pair(candidates, replacements[compatible])
            if pair is not None:
                return np.vstack((np.delete(local, [a, b], axis=0), candidates[first], *pair)), "double_swap"
    if max_exchange == 2:
        return None, ""

    by_three_removed = defaultdict(list)
    interested = count[i] == 3
    offered = i[interested].reshape(-1, 3)
    removed_triples = np.sort(j[interested].reshape(-1, 3), axis=1)
    for (a, b, c), (first, _, _) in zip(removed_triples, offered, strict=True):
        by_three_removed[a, b, c].append(first)
    incident = defaultdict(set)
    for a, b in by_two_removed:
        incident[a].add(b)
        incident[b].add(a)
    # A disconnected triple can only gain if one of its smaller parts already gains.
    connected = set(by_three_removed)
    for a, adjacent in incident.items():
        connected.update(tuple(sorted((a, b, c))) for b, c in combinations(adjacent, 2))
    for triple in sorted(connected):
        indexes = [*by_three_removed[triple]]
        for pair in combinations(triple, 2):
            indexes.extend(by_two_removed[pair])
        for tile in triple:
            indexes.extend(by_removed[tile])
        replacement = compatible_four(candidates, indexes)
        if replacement is not None:
            return np.vstack((np.delete(local, triple, axis=0), replacement)), "triple_swap"
    return None, ""


def checked_layout(selected, local, fixed, extra=1):
    if selected is None:
        return None, math.inf
    if len(selected) != len(local) + extra:
        raise RuntimeError("Wrong number of squares in the selected patch")
    i, j = cKDTree(selected[:, :2]).query_pairs(1.415, output_type="ndarray").T
    if np.any(collides(selected[i], selected[j])):
        raise RuntimeError("The selected patch contains overlaps")
    layout = np.vstack((fixed, selected))
    return layout, float(max(spans(layout)))


def cap_sites(candidates, local, max_sites, rng, diverse=False):
    if len(candidates) <= max_sites:
        return candidates

    # Keep the original placements and prioritize the generated sites that rule out the fewest of them.
    neighbors = min(7, len(local))
    d, which = cKDTree(local[:, :2]).query(candidates[:, :2], k=range(1, neighbors + 1))
    group = np.repeat(np.arange(len(candidates)), neighbors)
    clashes = collides(candidates[group], local[which.ravel()]).reshape(len(candidates), neighbors).sum(axis=1)
    cost = np.where(d[:, 0] == 0, -1, clashes) + 0.1 * rng.random(len(candidates))
    if diverse:
        unchanged = set(map(tuple, np.round(local, 8)))
        protected = np.array([tuple(row) in unchanged for row in np.round(candidates, 8)])
        cost[protected] = -2
    ranking = np.argsort(cost)
    if diverse:
        bins = np.floor(candidates / [0.105, 0.105, 0.056]).astype(int)
        _, order = np.unique(bins[ranking], axis=0, return_index=True)
        ranking = ranking[np.sort(order)]
    return candidates[ranking[:max_sites]]


def patch(job, backend="milp", max_sites=1400, tangencies=False, *, comparison=None, min_changed=0,
          interface_slack=0.0):
    n, pose, cavity, index, length, radius, seconds, max_exchange = job
    center = cavity[:2]
    rng = np.random.default_rng(86479 + n * 17 + index)
    inside = (np.abs(pose[:, :2] - center) <= radius).all(axis=1)
    local, fixed = pose[inside], pose[~inside]
    pools = [[cavity], *phases(local, center, length, radius, rng), *wall_sites(local, center)]
    if tangencies:
        from autoresearch.temp2.contact_sites import centers_at_contacts, contact_angles

        pools.extend(centers_at_contacts(pose, center, radius, length, contact_angles(local)))
    added = np.vstack(pools)
    half = half_extent(added[:, 2, None])
    ok = ((added[:, :2] >= half).all(axis=1) & (added[:, :2] <= length - half).all(axis=1)
          & (np.abs(added[:, :2] - center) <= radius).all(axis=1))
    candidates = np.vstack((local, added[ok]))
    _, indices = np.unique(np.round(candidates, 8), axis=0, return_index=True)
    candidates = candidates[np.sort(indices)]
    candidates = candidates[vacant(candidates, fixed, margin=MARGIN - interface_slack)]
    if len(candidates) < len(local) + 1:
        if backend == "sat":
            return (n, index, radius, len(local), len(candidates), 0, "too_few_sites", 0., 0., math.inf), None
        return (n, index, radius, len(local), len(candidates), 0, "too_few_sites", 0), None
    if backend == "milp":
        exchanged, rule = direct_exchange(candidates, local, max_exchange)
        if exchanged is not None:
            layout, side = checked_layout(exchanged, local, fixed)
            return (n, index, radius, len(local), len(candidates), 0, rule, side), layout
        if seconds <= 0:
            return (n, index, radius, len(local), len(candidates), 0, "exchange_exhausted", math.inf), None

    candidates = cap_sites(candidates, local, max_sites, rng, tangencies)

    i, j = cKDTree(candidates[:, :2]).query_pairs(1.415, output_type="ndarray").T
    conflicts = collides(candidates[i], candidates[j])
    i, j = i[conflicts], j[conflicts]
    if backend == "sat":
        from autoresearch.temp2.packing_sat import select

        changed = None
        if min_changed:
            distance, nearest = cKDTree(comparison[:, :2]).query(candidates[:, :2])
            angle = (candidates[:, 2] - comparison[nearest, 2] + np.pi/4) % (np.pi/2) - np.pi/4
            changed = (distance > 0.095) | (np.abs(angle) > 0.07)
        selected, status, groups, setup, elapsed = select(candidates, local, i, j, len(local) + 1, seconds,
                                                          changed=changed, min_changed=min_changed)
        layout, side = checked_layout(selected, local, fixed)
        return (n, index, radius, len(local), len(candidates), groups, status, setup, elapsed, side), layout
    cliques = list(clique_rows(candidates))
    edges = np.arange(len(i))
    rows = np.concatenate((edges, edges, *(len(i) + k + np.zeros(len(c), dtype=int) for k, c in enumerate(cliques))))
    cols = np.concatenate((i, j, *cliques))
    matrix = coo_matrix((np.ones(len(rows)), (rows, cols)), shape=(len(i) + len(cliques), len(candidates))).tocsc()
    exact_count = LinearConstraint(np.ones((1, len(candidates))), len(local) + 1, len(local) + 1)
    limits = LinearConstraint(matrix, 0, 1)
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", category=RuntimeWarning, message="Unrecognized options.*")
        result = milp(np.zeros(len(candidates)), integrality=np.ones(len(candidates)), bounds=Bounds(0, 1),
                      constraints=(limits, exact_count), options={"time_limit": seconds, "threads": 1})
    selected = None if result.x is None else candidates[result.x > 0.5]
    layout, side = checked_layout(selected, local, fixed)
    return (n, index, radius, len(local), len(candidates), len(cliques), result.status, side), layout


def run(args):
    seeds = dict(groups(args.seeds))
    with args.targets.open(encoding="utf-8-sig", newline="") as handle:
        sides = {int(r['n']): float(r['L']) for r in csv.DictReader(handle)}
    jobs = []
    with args.placements.open(encoding="utf-8", newline="") as handle:
        for k, row in enumerate(csv.DictReader(handle)):
            n = int(row['n'])
            if args.sizes and n not in args.sizes:
                continue
            length = sides[n] - 3e-6
            pose = np.asarray(seeds[n - 1], dtype=float)
            pose[:, :2] *= 1 + 3e-9
            pose = recenter(pose, length)
            cavity = np.array([float(row[c]) for c in ('x', 'y', 'angle')])
            cavity[:2] -= 1.5e-6
            for radius in args.radii:
                jobs.append((n, pose, cavity, k, length, radius, args.seconds, args.max_exchange))

    args.output.mkdir(parents=True, exist_ok=False)
    candidates = {}
    best = {}
    with ((args.output / "trials.csv").open("w", encoding="utf-8", newline="") as log,
          ProcessPoolExecutor(max_workers=args.workers) as pool):
        writer = csv.writer(log, lineterminator="\n")
        fields = ("n", "cavity", "radius", "patch_squares", "sites", "cliques", "status")
        if args.backend == "sat":
            fields += ("setup_seconds", "solver_seconds")
        writer.writerow((*fields, "side"))
        requests = [pool.submit(patch, job, args.backend, args.max_sites, args.tangencies) for job in jobs]
        for index, result in enumerate(as_completed(requests), 1):
            row, pose = result.result()
            n, *_, side = row
            writer.writerow(row)
            log.flush()
            if pose is not None and side < best.get(n, sides[n]) - 1e-8:
                best[n], candidates[n] = side, list(decimal_rows(pose))
                save_candidates(args.output / "candidate.csv", candidates)
                print(f"n={n} side {sides[n]:.12f} to {side:.12f}", flush=True)
            if index % 12 == 0:
                print(f"{index}/{len(jobs)} patches", flush=True)
    save_candidates(args.output / "candidate.csv", candidates)
    print(f"Completed {len(jobs)} patches with {len(candidates)} candidate groups", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seeds", type=Path, required=True)
    parser.add_argument("--targets", type=Path, required=True)
    parser.add_argument("--placements", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seconds", type=float, default=3, help="Solver time per patch, or zero for direct exchanges only")
    parser.add_argument("--max-exchange", type=int, choices=(2, 3), default=3)
    parser.add_argument("--backend", choices=("milp", "sat"), default="milp")
    parser.add_argument("--max-sites", type=int, default=1400)
    parser.add_argument("--tangencies", action="store_true", help="Include intersections of contact boundaries")
    parser.add_argument("--sizes", nargs="+", type=int)
    parser.add_argument("--radii", nargs="+", type=float, default=(2.65, 3.50, 4.30))
    parser.add_argument("--workers", type=int, default=3)
    args = parser.parse_args()
    if args.backend == "sat" and args.seconds <= 0:
        parser.error("SAT needs a positive time limit")
    run(args)
