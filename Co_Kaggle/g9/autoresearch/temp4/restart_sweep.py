"""Screen and certify a large bank of full-count n=367 restart layouts."""

import argparse
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor, as_completed
import csv
import ctypes
from hashlib import blake2b
import json
import math
from pathlib import Path
from time import perf_counter

import numpy as np

from autoresearch.common.certify_deltas import load_reference
from autoresearch.common.geometry import groups, save_candidates
from autoresearch.common.polish import add_clearance, decimal_rows, normalize, pair_geometry, spans, try_step
from autoresearch.common.score_official import verify
from autoresearch.temp2.search_gpu import CLEARANCE, Pressure, recenter
from autoresearch.temp4.balance_bands import BASELINE, DATED, N, PREVIOUS, ROOT
from autoresearch.temp4.fit_junction import TARGET, evaluate, fit


FAMILIES = ('seam_slide', 'seam_twist', 'split_tilted_strip', 'counter_slide',
            'two_site_release', 'cavity_reinsert')
BATCH = 192
WORK = ROOT / 'temp4'
HOLD_PER_GROUP = 15


def load_parents(incumbent):
    paths = []
    for folder, pattern, count in (
        (PREVIOUS / 'full_inputs', '*.csv', 3),
        (WORK / 'n367_100m/run', 'full_ejected_*.csv', 8),
        (WORK / 'n367_target/junction_soft/full_layouts', '*.csv', 5),
        (WORK / 'n367_target/junction_novel/full_layouts', '*.csv', 6),
        (WORK / 'n367_target/junction_slack/repair_seeds', '*.csv', 4),
        (WORK / 'n367_target/junction_slack_novel/repair_seeds', '*.csv', 1),
    ):
        available = sorted(folder.glob(pattern))
        if available:
            selected = np.linspace(0, len(available) - 1, min(len(available), count), dtype=int)
            paths.extend(available[i] for i in selected)

    seeds = [(BASELINE.as_posix(), incumbent)]
    for path in paths:
        matching = dict(groups(path)).get(N)
        if matching is not None:
            seeds.append((path.as_posix(), np.asarray(matching, dtype=float)))
    for folder in ('elastic', 'novel_compression', 'slack_refits'):
        path = WORK / 'n367_target' / folder / 'closest_pressure.npy'
        if path.is_file():
            seeds.append((path.as_posix(), np.load(path)))

    seen = set()
    for label, pose in seeds:
        normalized = normalize(pose)
        key = np.round(normalized, 10).tobytes()
        if key in seen:
            continue
        seen.add(key)
        i, j, _, _, _, _, dots, relative, support = pair_geometry(normalized, 1.48)
        mixed = (np.abs(normalized[i, 2]) > .12) != (np.abs(normalized[j, 2]) > .12)
        close = np.max(np.abs(dots), axis=1) - support < .075
        eligible = mixed & close & (np.abs(np.sin(2 * relative)) > .2)
        seams = np.column_stack((i[eligible], j[eligible]))
        if not len(seams):
            seams = np.column_stack((i[close], j[close]))
        if not len(seams):
            raise ValueError(f'No nearby sites in {label}')
        yield label, normalized, seams


def propose(parent, incidence, family, rng, aim):
    first, second = incidence[rng.integers(len(incidence))]
    pose = parent.copy()
    center = (pose[first, :2] + pose[second, :2]) / 2
    normal = pose[second, :2] - pose[first, :2]
    normal /= np.linalg.norm(normal)
    tangent = np.array([-normal[1], normal[0]])
    xy = pose[:, :2] - center
    u, v = xy @ tangent, xy @ normal
    weight = np.exp(-0.5 * ((u / rng.uniform(1.4, 6.5))**2 + (v / rng.uniform(.8, 2.8))**2))
    move = rng.uniform(.045, .58) * rng.choice((-1, 1))
    angle = rng.uniform(.12, .70) * move
    if family == 0:
        slide = weight * (1 + np.tanh(v / .45)) / 2
        pose[:, :2] += move * slide[:, None] * tangent
    elif family == 1:
        twist = angle * weight * np.tanh(v / .55)
        c, s = np.cos(twist), np.sin(twist)
        x, y = xy.T
        pose[:, :2] = center + np.column_stack((c*x - s*y, s*x + c*y))
        pose[:, 2] += twist
    elif family == 2:
        tilted = np.abs(pose[:, 2]) > .12
        split = weight * np.tanh((u - rng.uniform(-1.6, 1.6)) / .55) * tilted
        pose[:, :2] += move * split[:, None] * (tangent + .3 * normal)
        pose[:, 2] += angle * split
    elif family == 3:
        other = incidence[rng.integers(len(incidence))]
        alternate = pose[other, :2].mean(axis=0)
        delta = pose[:, :2] - alternate
        joined = np.exp(-0.5 * ((delta / rng.uniform(1.3, 3.2, 2))**2).sum(axis=1))
        slide = weight - joined
        pose[:, :2] += move * slide[:, None] * tangent
        pose[:, 2] += angle * weight * np.tanh(u)
    elif family == 4:
        pose[[first, second], 2] = pose[[second, first], 2] + (angle, -angle)
        pose[[first, second], :2] += np.array([move*tangent, -.7*move*tangent])
        pose[:, :2] += .22 * move * (weight * np.tanh(v / .65))[:, None] * normal
    else:
        pose[first, :2] += move * (tangent + rng.uniform(-.9, .9) * normal)
        trial_angle = rng.choice((pose[first, 2], pose[second, 2], 0., -np.pi/4, np.pi/4))
        pose[first, 2] = trial_angle + angle
        pose[:, :2] -= .25 * move * weight[:, None] * tangent
    return recenter(pose, aim), abs(move)


def setup_screen(library, parents, aims, seed):
    global screen_context
    binding = Pressure(library)
    short_fit = binding.library.screen_pose
    pointer = binding.pointer
    short_fit.argtypes = [pointer, ctypes.c_int, ctypes.c_double, ctypes.c_double, ctypes.c_double,
                          ctypes.c_int, ctypes.c_int, pointer]
    short_fit.restype = None
    screen_context = binding, short_fit, parents, aims, seed


def screen_batch(interval):
    binding, short_fit, parents, aims, seed = screen_context
    count = len(parents)
    rank_groups = defaultdict(list)
    trials = []
    stats = np.empty(3, dtype=float)
    stats_ptr = stats.ctypes.data_as(binding.pointer)
    for index in range(*interval):
        parent_id = index % count
        family = (index // count) % len(FAMILIES)
        box_no = (index // (count * len(FAMILIES))) % len(aims)
        aim = aims[box_no]
        _, parent, incidence = parents[parent_id]
        rng = np.random.default_rng(np.random.SeedSequence([seed, index]))
        pose, amplitude = propose(parent, incidence, family, rng, aim)
        start_hash = blake2b(pose, digest_size=16).hexdigest()
        warm_space = .014 + .22 * amplitude
        short_fit(pose.ctypes.data_as(binding.pointer), N, aim, warm_space, CLEARANCE, 16, 36, stats_ptr)
        loss, violation, evaluations = stats
        centered_parent = parent[:, :2] + (aim - spans(parent)) / 2
        moved = int(np.count_nonzero(((pose[:, :2] - centered_parent)**2).sum(axis=1) > .09**2))
        row = (index, parent_id, FAMILIES[family], aim, amplitude, start_hash, int(evaluations),
               float(loss), float(violation), moved)
        trials.append(row)
        group = family, box_no, moved >= 7, amplitude >= .27
        rank_groups[group].append(((float(loss), float(violation), index), row, pose))
    leaders = {key: sorted(batch, key=lambda x: x[0])[:3] for key, batch in rank_groups.items()}
    return trials, leaders


def screening(args, pool):
    columns = ('id', 'parent', 'family', 'aim', 'amplitude', 'start_hash', 'gradient_evaluations',
               'loss', 'max_violation', 'moved_centers')
    start = perf_counter()
    selected = defaultdict(list)
    seen = set()
    evaluations = 0
    intervals = [(j, min(args.starts, j + BATCH)) for j in range(0, args.starts, BATCH)]
    with (args.output / 'screen_trials.csv').open('x', encoding='utf-8', newline='') as file:
        writer = csv.writer(file, lineterminator='\n')
        writer.writerow(columns)
        for batch, leaders in pool.map(screen_batch, intervals):
            for row in batch:
                if row[5] in seen:
                    raise ValueError(f'Duplicate start {row[0]}')
                seen.add(row[5])
                evaluations += row[6]
            writer.writerows(batch)
            file.flush()
            for key, group in leaders.items():
                selected[key] = sorted(selected[key] + group, key=lambda x: x[0])[:HOLD_PER_GROUP]
            if len(seen) % (BATCH * 16) == 0 or len(seen) == args.starts:
                print(f'Screened {len(seen):,}/{args.starts:,} starts after {perf_counter() - start:.1f}s', flush=True)

    # Loss scales with box size. Keep representatives for each box and move family.
    finalists = []
    buckets = sorted(selected, key=lambda key: (not key[2], not key[3], key[1], key[0]))
    for rank in range(HOLD_PER_GROUP):
        for key in buckets:
            if rank < len(selected[key]):
                _, row, pose = selected[key][rank]
                finalists.append((row, pose))
    finalists = finalists[:args.refits]
    np.savez_compressed(args.output / 'screen_finalists.npz', ids=[r[0] for r, _ in finalists],
                        poses=[pose for _, pose in finalists])
    return finalists, evaluations


def refit(library, screen, pose, before):
    native = Pressure(library)
    aim = screen[3]
    fitted = native.repair(pose, aim, 380)
    if aim > TARGET:
        fitted = native.repair(fitted, TARGET, 260)
    centered, (violation, loss) = evaluate(native, fitted, TARGET)
    safe = add_clearance(centered)
    side = float(max(spans(safe))) if safe is not None else math.inf
    if safe is not None and side < before + .0025:
        candidate = try_step(normalize(safe), .0035, release_upright=True, method='highs-ipm')
        candidate_side = float(max(spans(candidate)))
        if candidate_side < side:
            side, safe = candidate_side, candidate
    return (screen[0], screen[1], screen[2], aim, loss, violation, side), centered, safe


def deep_fit(library, previous, pose, seed):
    result, candidate, pressure = fit(library, str(previous[0]), pose, 0, seed + previous[0], 5)
    return (previous[0], previous[1], previous[2], previous[3], result[4], result[3], result[-1]), pressure, candidate


def refine(args, pool, finalists, before, families=FAMILIES):
    best_side = before
    best_exact = None
    best_id = None
    checked = 0

    def run_phase(path, fn, jobs, closest_count):
        nonlocal best_side, best_exact, best_id, checked
        leaders = []
        closest = None
        with (args.output / path).open('x', encoding='utf-8', newline='') as file:
            writer = csv.writer(file, lineterminator='\n')
            writer.writerow(('id', 'parent', 'family', 'aim', 'loss', 'max_violation', 'estimated_side',
                             'verified_side', 'verification'))
            pending = [pool.submit(fn, *job) for job in jobs]
            for done, future in enumerate(as_completed(pending), 1):
                result, pose, safe = future.result()
                index, _, _, _, loss, violation, side = result
                exact = None
                reason = ''
                if safe is not None and side < best_side + 1e-10:
                    rows = list(decimal_rows(safe))
                    _, _, exact, reason = verify((N, rows))
                    checked += 1
                    if exact is not None and float(exact) < best_side:
                        best_side, best_exact, best_id = float(exact), exact, index
                        save_candidates(args.output / 'best_367.csv', {N: rows})
                        print(f'Start {index}: v20 side {exact}', flush=True)
                writer.writerow((*result, exact, reason))
                file.flush()
                leaders.append(((violation, loss, index), result, pose))
                if safe is not None and (closest is None or (side, index) < closest[:2]):
                    closest = side, index, safe
                if done % 24 == 0 or done == len(jobs):
                    print(f'{path}: {done}/{len(jobs)}', flush=True)

        if closest is not None:
            side, index, pose = closest
            coords = list(decimal_rows(pose))
            _, _, exact, reason = verify((N, coords))
            checked += 1
            save_candidates(args.output / path.replace('_trials.csv', '_closest.csv'), {N: coords})
            diagnostic = {'id': index, 'estimated_side': side, 'verified_side': exact, 'reason': reason}
        else:
            diagnostic = None
        ordered = sorted(leaders, key=lambda x: x[0])
        # Keep a share for the best residuals and a share for different move types.
        top = ordered[:closest_count // 2]
        used = {pick[1][0] for pick in top}
        for family in families:
            leader = next((pick for pick in ordered if pick[1][2] == family and pick[1][0] not in used), None)
            if leader is not None and len(top) < closest_count:
                used.add(leader[1][0])
                top.append(leader)
        top.extend(pick for pick in ordered if pick[1][0] not in used)
        return top[:closest_count], diagnostic

    library = args.library.resolve()
    leads, first = run_phase('refit_trials.csv', refit, [(library, r, pose, before) for r, pose in finalists], args.deep)
    _, last = run_phase('deep_trials.csv', deep_fit, [(library, r, pose, args.seed) for _, r, pose in leads], 0)
    return {'refits': len(finalists), 'deeper_refits': len(leads), 'v20_checks': checked,
            'refit_closest': first, 'deep_closest': last, 'verified_gain_side': best_exact, 'winning_id': best_id}


def run(args):
    report, lengths, layouts = load_reference(BASELINE, DATED / 'submission_9.json', DATED / 'submission_9_verified_sides.csv')
    before = float(lengths[N])
    parents = list(load_parents(np.asarray(layouts[N], dtype=float)))
    aims = (TARGET, before - .00005, before + .012)
    args.output.mkdir(parents=True, exist_ok=False)
    config = {'n': N, 'target': TARGET, 'starts': args.starts, 'seed': args.seed, 'aims': aims,
              'requested_refits': args.refits, 'requested_deep_refits': args.deep, 'workers': args.workers,
              'parents': [label for label, _, _ in parents], 'families': FAMILIES,
              'baseline_sha256': report['sha256'], 'baseline_side': lengths[N]}
    (args.output / 'config.json').write_text(json.dumps(config, indent=2) + '\n', encoding='utf-8')
    start = perf_counter()
    print(f'{len(parents)} parents, {args.starts:,} fresh starts, {args.workers} CPU workers', flush=True)
    with ProcessPoolExecutor(max_workers=args.workers, initializer=setup_screen,
                             initargs=(args.library.resolve(), parents, aims, args.seed)) as pool:
        finalists, evaluations = screening(args, pool)
        results = refine(args, pool, finalists, before)
    result = {**config, **results, 'gradient_evaluations': evaluations,
              'elapsed_seconds': perf_counter() - start}
    (args.output / 'result.json').write_text(json.dumps(result, indent=2) + '\n', encoding='utf-8')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output', type=Path)
    parser.add_argument('--library', type=Path, required=True)
    parser.add_argument('--starts', type=int, default=81920)
    parser.add_argument('--refits', type=int, default=144)
    parser.add_argument('--deep', type=int, default=36)
    parser.add_argument('--workers', type=int, default=4)
    parser.add_argument('--seed', type=int, default=36780419)
    args = parser.parse_args()
    if min(args.starts, args.refits, args.deep, args.workers, args.seed) < 1:
        parser.error('run budgets, worker count and seed must be positive')
    run(args)
