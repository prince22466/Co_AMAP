"""Insert a square into independently constructed near-miss layouts and relax."""

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import csv
import math
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree

from autoresearch.common.geometry import groups
from autoresearch.common.polish import add_clearance, decimal_rows, half_extent, normalize, spans, try_step
from autoresearch.temp2.search_gpu import Pressure, recenter, save_candidates


def insertions(pose, length, count, *, focus=None, spacing=0.43):
    sides = np.broadcast_to(length, (2,))
    axes = [np.linspace(0.5, side - 0.5, math.ceil((side - 1) / 0.105) + 1) for side in sides]
    x, y = np.meshgrid(*axes)
    centers = np.column_stack((x.ravel(), y.ravel()))
    if focus is not None:
        center, radius = focus
        centers = centers[(np.abs(centers - center) <= radius).all(axis=1)]
    if not len(centers):
        return
    _, nearest = cKDTree(pose[:, :2]).query(centers, k=min(12, len(pose)))
    nearest = np.reshape(nearest, (len(centers), -1))
    neighbors = pose[nearest]
    dx, dy = np.moveaxis(centers[:, None, :] - neighbors[:, :, :2], -1, 0)
    neighbor_angle = neighbors[:, :, 2]
    cos = np.cos(neighbor_angle)
    sin = np.sin(neighbor_angle)
    fixed_projection = np.maximum(np.abs(dx * cos + dy * sin), np.abs(-dx * sin + dy * cos))
    typical = np.median(pose[np.abs(pose[:, 2]) > 0.01, 2]) if np.any(np.abs(pose[:, 2]) > 0.01) else 0
    angles = np.unique(np.r_[np.deg2rad([-45, -35, -25, -15, -5, 0, 5, 15, 25, 35, 45]), typical])
    options = []
    for angle in angles:
        c, s = np.cos(angle), np.sin(angle)
        extent = half_extent(angle)
        projection = np.maximum(np.abs(dx * c + dy * s), np.abs(-dx * s + dy * c))
        overlap = np.maximum(0, 0.5 + half_extent(neighbor_angle - angle) - np.maximum(projection, fixed_projection))
        energy = np.sum(overlap**2, axis=1)
        safe = ((centers >= extent).all(axis=1) & (centers <= sides - extent).all(axis=1))
        choices = np.flatnonzero(safe)
        for i in choices[np.argsort(energy[choices])[: 4 * count]]:
            options.append((energy[i], np.array([*centers[i], angle])))

    picked = []
    for energy, tile in sorted(options, key=lambda option: option[0]):
        if all(np.linalg.norm(tile[:2] - prior[:2]) > spacing for prior in picked):
            picked.append(tile)
            yield energy, np.vstack((pose, tile))
            if len(picked) == count:
                break


def run_size(n, donor, before, target, library, count, focus=None):
    pressure = Pressure(library)
    centered = recenter(donor, target)
    if focus is not None:
        center, radius = focus
        focus = (center + centered[0, :2] - donor[0, :2], radius)
    starts = list(insertions(centered, target, count, focus=focus))
    best_side = before
    best_rows = None
    trials = []
    finalists = []
    for index, (initial, pose) in enumerate(starts):
        warm = (0.03, 0.08, 0.16, 0.26)[index % 4]
        for length, iterations in ((target + warm, 230), (target + warm * 0.3, 380), (target, 850)):
            pose = pressure.repair(pose, length, iterations)
        loss, _, overlap = pressure.objective(recenter(pose, target).ravel(), n, target)
        safe = add_clearance(pose)
        side = float(max(spans(safe))) if safe is not None else math.inf
        trials.append((n, index, initial, warm, loss, overlap, side))
        if side < before + 0.035:
            finalists.append((side, safe))
    for side, pose in sorted(finalists, key=lambda option: option[0])[:5]:
        if side >= best_side - 1e-8:
            for trust in (0.009, 0.003):
                pose = try_step(normalize(pose), trust, release_upright=True)
        side = float(max(spans(pose)))
        if side < best_side - 1e-8:
            best_side, best_rows = side, list(decimal_rows(pose))
    return n, trials, best_side, best_rows


def main(args):
    donors = dict(groups(args.seeds))
    targets = [line.split() for line in args.targets.read_text(encoding="utf-8-sig").splitlines() if line.strip()]
    args.output.mkdir(parents=True, exist_ok=False)
    candidates = {}
    with ProcessPoolExecutor(max_workers=args.workers) as pool, (args.output / "trials.csv").open("w", newline="") as out:
        writer = csv.writer(out, lineterminator="\n")
        writer.writerow(("n", "start", "initial_loss", "warm_margin", "final_loss", "violation", "dilated_side"))
        jobs = []
        for n_text, side_text, record_text, *_ in targets:
            n = int(n_text)
            before, record = float(side_text), float(record_text)
            target = before - max(4e-7, 0.02 * (before - record))
            jobs.append(pool.submit(run_size, n, np.asarray(donors[n - 1], dtype=float), before, target,
                                    args.library, args.starts))
        for pending in as_completed(jobs):
            n, trials, side, accepted = pending.result()
            writer.writerows(trials)
            out.flush()
            if accepted is not None:
                candidates[n] = accepted
            save_candidates(args.output / "candidate.csv", candidates)
            best = min((row[-1] for row in trials), default=math.inf)
            print(f"n={n} starts={len(trials)} best_dilated={best:.12f} candidate={side:.12f}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seeds", type=Path, required=True)
    parser.add_argument("--targets", type=Path, required=True)
    parser.add_argument("--library", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--starts", type=int, default=24)
    parser.add_argument("--workers", type=int, default=2)
    main(parser.parse_args())
