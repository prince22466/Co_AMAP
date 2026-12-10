"""Repack an entire tilted strip and its neighboring upright rows with SAT."""

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import csv
import math
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree

from local_patch import collides, phases, vacant
from autoresearch.common.geometry import groups
from autoresearch.common.polish import decimal_rows, half_extent, spans
from autoresearch.temp2.contact_patch import cap_sites, checked_layout
from autoresearch.temp2.contact_sites import centers_at_contacts, contact_angles
from autoresearch.temp2.packing_sat import select
from autoresearch.temp2.search_gpu import recenter, save_candidates


def bank_images(layout, length):
    for rotation in range(4):
        angle = rotation * np.pi / 2
        c, s = np.cos(angle), np.sin(angle)
        q = layout.copy()
        q[:, :2] = layout[:, :2] @ np.array([[c, s], [-s, c]])
        q[:, 2] += angle
        for reflected in (False, True):
            p = q.copy()
            if reflected:
                p[:, 0] *= -1
                p[:, 2] *= -1
            yield recenter(p, length)


def strip(job):
    n, near, donors, length, width, offset, max_sites, seconds, max_replacements = job
    pose = recenter(near, length)
    tilted = pose[np.abs(pose[:, 2]) > 0.1, :2]
    if len(tilted) < 4:
        return (n, width, offset, 0, 0, 0, "too_few_tilted", 0., 0., math.inf), None
    center = tilted.mean(axis=0)
    p = tilted - center
    _, axes = np.linalg.eigh(p.T @ p)
    along, normal = axes[:, 1], axes[:, 0]
    center += offset * normal

    def inside(xy, extra=0):
        return np.abs((xy - center) @ normal) <= width + extra

    movable = inside(pose[:, :2])
    local, fixed = pose[movable], pose[~movable]
    rng = np.random.default_rng(311111 + n)
    intervals = p @ along
    pools = [local]
    for step in np.linspace(max(intervals.min(), -0.65 * length), min(intervals.max(), 0.65 * length), 7):
        junction = center + step * along
        around = local[(np.abs(local[:, :2] - junction) <= 3).all(axis=1)]
        if len(around):
            pools.extend(phases(around, junction, length, 3.2, rng))
    # A fixed square can intersect the contact contour of a movable square across the strip edge.
    boundary = pose[inside(pose[:, :2], np.sqrt(2) + 1e-8)]
    pools.extend(centers_at_contacts(boundary, np.full(2, length / 2), length / 2, length, contact_angles(local)))
    for donor in donors:
        pools.extend(bank_images(donor, length))

    candidates = np.vstack(pools)
    half = half_extent(candidates[:, 2, None])
    valid = ((candidates[:, :2] >= half - 1e-11).all(axis=1)
             & (candidates[:, :2] <= length - half + 1e-11).all(axis=1) & inside(candidates[:, :2]))
    candidates = candidates[valid]
    _, indices = np.unique(np.round(candidates, 8), axis=0, return_index=True)
    candidates = candidates[np.sort(indices)]
    candidates = candidates[vacant(candidates, fixed)]
    need = n - len(fixed)
    if len(candidates) < need:
        return (n, width, offset, len(local), len(candidates), 0, "too_few_sites", 0., 0., math.inf), None
    candidates = cap_sites(candidates, local, max_sites, rng, True)
    i, j = cKDTree(candidates[:, :2]).query_pairs(1.415, output_type="ndarray").T
    conflicts = collides(candidates[i], candidates[j])
    selected, status, cliques, setup, elapsed = select(candidates, local, i[conflicts], j[conflicts], need, seconds,
                                                       max_replacements)
    finished, side = checked_layout(selected, local, fixed, n - len(near))
    return (n, width, offset, len(local), len(candidates), cliques, status, setup, elapsed, side), finished


def run(args):
    seeds = dict(groups(args.seeds))
    sizes = {m + args.extra for m in seeds}
    donors = {n: [] for n in sizes}
    for path in args.donors:
        for n, rows in groups(path):
            if n in sizes:
                donors[n].append(np.asarray(rows, dtype=float))
    with args.targets.open(encoding="utf-8-sig", newline="") as handle:
        sides = {int(r['n']): float(r['L']) for r in csv.DictReader(handle)}

    args.output.mkdir(parents=True, exist_ok=False)
    best = {}
    alternatives = {}
    with ((args.output / "trials.csv").open("w", encoding="utf-8", newline="") as log,
          ProcessPoolExecutor(max_workers=args.workers) as pool):
        writer = csv.writer(log, lineterminator="\n")
        writer.writerow(("n", "half_width", "offset", "movable", "sites", "cliques", "status",
                         "setup_seconds", "solver_seconds", "side"))
        jobs = []
        for m, rows in seeds.items():
            n = m + args.extra
            pose = np.asarray(rows, dtype=float)
            pose[:, :2] *= 1 + 3e-9
            for width in args.widths:
                for offset in (0., 0.65):
                    jobs.append(pool.submit(strip, (n, pose, donors[n], sides[n] - args.margin, width, offset,
                                                     args.max_sites, args.seconds, args.max_replacements)))
        for index, result in enumerate(as_completed(jobs), 1):
            row, layout = result.result()
            n, *_, side = row
            writer.writerow(row)
            log.flush()
            if layout is not None and side < best.get(n, sides[n]) - 1e-8:
                best[n], alternatives[n] = side, list(decimal_rows(layout))
                save_candidates(args.output / "candidate.csv", alternatives)
                print(f"n={n} side {sides[n]:.12f} to {side:.12f}", flush=True)
            if index % 8 == 0:
                print(f"{index}/{len(jobs)} strip trials", flush=True)
    save_candidates(args.output / "candidate.csv", alternatives)
    print(f"Completed {len(jobs)} strip trials with {len(alternatives)} candidate groups", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seeds", type=Path, required=True)
    parser.add_argument("--targets", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--donors", nargs="*", type=Path, default=[])
    parser.add_argument("--max-sites", type=int, default=4800)
    parser.add_argument("--seconds", type=float, default=12.)
    parser.add_argument("--margin", type=float, default=5e-5)
    parser.add_argument("--extra", type=int, choices=(1, 2), default=1)
    parser.add_argument("--max-replacements", type=int)
    parser.add_argument("--widths", nargs="+", type=float, default=(2.4, 3.8, 5.3))
    parser.add_argument("--workers", type=int, default=3)
    run(parser.parse_args())
