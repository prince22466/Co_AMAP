"""Probe collective displacements that preserve the incumbent's tight contacts."""

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import csv
from decimal import Decimal
import json
from pathlib import Path

import numpy as np
from scipy.sparse import coo_matrix, eye, vstack
from scipy.sparse.linalg import splu

from autoresearch.common.geometry import groups, save_candidates
from autoresearch.common.polish import decimal_rows, pair_geometry
from autoresearch.temp2.search_gpu import Pressure, recenter
from autoresearch.temp4.tighten_roundtrip import evaluate_transports
from autoresearch.temp5.refit import assess, float_side, refine
from autoresearch.temp5.setup import ROOT, targets


def pair_rows(pose, geometry, axes, sine_sign=None):
    i, j, dx, dy, ax, ay, dot, relative, _ = geometry
    rows = np.arange(len(i))
    direction = np.where(dot[rows, axes] >= 0, 1., -1.)
    x, y = ax[rows, axes] * direction, ay[rows, axes] * direction
    cosine, sine = np.cos(relative), np.sin(relative)
    if sine_sign is None:
        sine_sign = np.where(sine >= 0, 1., -1.)
    support_rate = (sine_sign * cosine - np.sign(cosine) * sine) / 2
    turn = -dx * y + dy * x
    rates = np.column_stack((-x, -y, (axes < 2) * turn + support_rate,
                            x, y, (axes >= 2) * turn - support_rate))
    columns = np.column_stack((3 * i[:, None] + np.arange(3), 3 * j[:, None] + np.arange(3)))
    return coo_matrix((rates.ravel(), (np.repeat(rows, 6), columns.ravel())),
                      shape=(len(rows), pose.size)).tocsr()


def wall_rows(pose, side, band):
    result = []
    c, s = np.cos(pose[:, 2]), np.sin(pose[:, 2])
    for angle_sign in (-1, 1):
        support = (c + angle_sign * s) / 2
        support_rate = (-s + angle_sign * c) / 2
        for axis in (0, 1):
            for direction, offset in ((1, 0), (-1, side)):
                gap = offset + direction * pose[:, axis] - support
                tiles = np.flatnonzero((gap < band) & (angle_sign * s >= -1e-4))
                rows = np.arange(len(tiles))
                cols = np.column_stack((3 * tiles + axis, 3 * tiles + 2))
                values = np.column_stack((np.full(len(tiles), direction), -support_rate[tiles]))
                wall = coo_matrix((values.ravel(), (np.repeat(rows, 2), cols.ravel())),
                                  shape=(len(rows), pose.size)).tocsr()
                result.append(wall.multiply((.016 / (.016 + np.maximum(0, gap[tiles])))[:, None]))
    return vstack(result, format='csr')


def largest_motion(delta):
    return max(np.max(np.linalg.norm(delta[:, :2], axis=1)), .71 * np.max(abs(delta[:, 2])))


def starts(pose, side, count):
    geometry = pair_geometry(pose, 1.53)
    i, j, _, _, ax, ay, dot, relative, support = geometry
    rows = np.arange(len(i))
    gaps = abs(dot) - support[:, None]
    face = np.argmax(gaps, axis=1)
    separation = gaps[rows, face]
    active = separation < .085
    tangent = pair_rows(pose, geometry, face)
    opposite = pair_rows(pose, geometry, face, np.where(relative >= 0, -1., 1.))
    cusp = active & (abs(np.sin(relative)) < 1e-4)
    weights = .016 / (.016 + np.maximum(0, separation))
    # Penalize first-order changes to tight gaps while allowing coordinated motion.
    matrix = vstack((tangent[active].multiply(weights[active, None]),
                     opposite[cusp].multiply(weights[cusp, None]), wall_rows(pose, side, .13)), format='csc')
    factor = splu((matrix.T @ matrix + .025 * eye(pose.size, format='csc')).tocsc())
    similarity = abs(ax * ax[rows, face, None] + ay * ay[rows, face, None])
    other = np.argmax(np.where(similarity < .985, gaps, -np.inf), axis=1)
    lose = separation - gaps[rows, other]
    difference = pair_rows(pose, geometry, other) - tangent
    pivots = np.flatnonzero(active & (lose < .28) & (np.abs(np.sin(2 * relative)) > .10))
    responses = []
    for pair in pivots:
        force = difference[pair].toarray().ravel()
        response = factor.solve(force).reshape(pose.shape)
        response /= largest_motion(response)
        reach = float(force @ response.ravel())
        if reach > 0:
            responses.append(((lose[pair] + .011) / reach, pair, response))
    chosen = []
    for reach, pair, response in sorted(responses, key=lambda row: row[0]):
        midpoint = (pose[i[pair], :2] + pose[j[pair], :2]) / 2
        if all(np.linalg.norm(midpoint - previous) >= 1.65 for previous in chosen):
            chosen.append(midpoint)
            if reach < .18:
                yield f'face_{i[pair]}_{j[pair]}', response, float(np.clip(reach * 1.16, .025, .14))
            if len(chosen) == count:
                break

    x, y = (pose[:, :2] / side).T
    wave_x = np.sin(np.pi * x) * np.sin(2 * np.pi * y)
    wave_y = np.sin(np.pi * y) * np.sin(2 * np.pi * x)
    zeros = np.zeros(len(pose))
    for name, field in (
            ('shear_x', np.c_[wave_x, zeros, .20 * wave_y]),
            ('shear_y', np.c_[zeros, wave_y, -.20 * wave_x]),
            ('twist', np.c_[wave_x, -wave_y, .70 * np.sin(np.pi * x) * np.sin(np.pi * y)])):
        response = factor.solve(field.ravel()).reshape(pose.shape)
        yield name, response / largest_motion(response), .08


def motions(pose, side, count, seed):
    yield 'unperturbed', 'baseline', 0., pose
    rng = np.random.default_rng(seed)
    for mode, move, amplitude in starts(pose, side, count):
        shuffled = move[rng.permutation(len(move))]
        for scale in (amplitude, -.70 * amplitude, .42 * amplitude):
            yield mode, 'coupled', scale, pose + scale * move
            yield mode, 'shuffled', scale, pose + scale * shuffled


def switched_faces(reference, pose):
    i, j, _, _, ax, ay, dot, _, support = pair_geometry(reference, 1.50)
    rows = np.arange(len(i))
    original = np.argmax(abs(dot), axis=1)
    angle = pose[:, 2]
    c, s = np.cos(angle), np.sin(angle)
    ux = np.column_stack((c[i], -s[i], c[j], -s[j]))
    uy = np.column_stack((s[i], c[i], s[j], c[j]))
    dx, dy = (pose[j, :2] - pose[i, :2]).T
    projections = abs(ux * dx[:, None] + uy * dy[:, None])
    choice = np.argmax(projections, axis=1)
    distinct = abs(ax[rows, original] * ax[rows, choice] + ay[rows, original] * ay[rows, choice]) < .985
    tight = abs(dot[rows, original]) - support < .075
    decisive = projections[rows, choice] - projections[rows, original] > .008
    return int(np.count_nonzero(tight & distinct & decisive))


def screen(job):
    n, label, family, index, mode, amount, pose, original, target, side, library, iterations, near = job
    native = Pressure(library)
    warm = side + (.006 if near else .019)
    fit_bound = side - .0006 if near else target
    start = recenter(pose, warm)
    _, (_, warm_loss) = assess(native, start, warm)
    for box, limit in ((warm, iterations), (side + .004, iterations), (fit_bound, 2 * iterations)):
        start = native.repair(start, box, limit)
    placed, (violation, loss) = assess(native, start, target)
    estimate, _ = float_side(placed)
    switched = switched_faces(original, placed)
    return (n, family, index, label, mode, amount, warm_loss, switched, violation, loss, estimate), placed


def finalists(records, limit):
    by_side = sorted(records, key=lambda item: (item[0][10], item[0][8]))
    by_violation = sorted(records, key=lambda item: (item[0][8], item[0][9]))
    unique = {}
    for row, pose in (*by_side[:limit], *by_violation[:limit]):
        unique[row[2]] = (row, pose)
    return unique.values()


def run(args):
    specs = {int(row['n']): row for row in targets()}
    best = {n: Decimal(specs[n]['incumbent_side']) for n in args.sizes}
    library = args.library.resolve()
    layouts = dict(groups(ROOT / 'incumbent.csv'))
    jobs = []
    for n in args.sizes:
        side = float(best[n])
        target = float(specs[n]['published_side'])
        pose = recenter(np.asarray(layouts[n], dtype=float), side)
        for index, (label, family, amount, moved) in enumerate(motions(pose, side, args.pivots, n + args.seed)):
            mode = label.split('_')[0]
            jobs.append((n, label, family, index, mode, amount, moved, pose, target, side, library,
                         args.iterations, args.near))

    args.output.mkdir(parents=True, exist_ok=False)
    results = {}
    with ProcessPoolExecutor(max_workers=args.workers) as pool, \
            (args.output / 'screen.csv').open('x', encoding='utf-8', newline='') as file:
        writer = csv.writer(file, lineterminator='\n')
        writer.writerow(('n', 'family', 'index', 'mode', 'driver', 'amplitude', 'initial_loss',
                         'face_switches', 'target_violation', 'target_loss', 'side_estimate'))
        futures = [pool.submit(screen, job) for job in jobs]
        for done, future in enumerate(as_completed(futures), 1):
            row, pose = future.result()
            writer.writerow(row)
            file.flush()
            results.setdefault(row[:2], []).append((row, pose))
            if done % 15 == 0 or done == len(futures):
                print(f'Screened {done}/{len(futures)} moves', flush=True)

        checked = {}
        receipts = {}
        improvements = {}
        futures = {}
        for (n, family), cases in results.items():
            refit_bound = float(best[n]) - .0006 if args.near else float(specs[n]['published_side'])
            for row, pose in finalists(cases, args.finalists):
                futures[pool.submit(refine, library, row, pose, refit_bound, float(best[n]))] = row
        for future in as_completed(futures):
            result, safe, _ = future.result()
            n, family, index, _, _, estimate, _ = result
            if safe is None:
                receipts[f'{n}_{family}_{index}'] = {'refit': result, 'checks': None}
                continue
            coords = list(decimal_rows(safe))
            checks = evaluate_transports(n, coords)
            csv_sides = [item['side'] for item in checks.values()]
            receipts[f'{n}_{family}_{index}'] = {'refit': result, 'checks': checks}
            if not all(csv_sides):
                continue
            actual = max(map(Decimal, csv_sides))
            key = n, family
            if key not in checked or actual < checked[key]:
                checked[key] = actual
                save_candidates(args.output / f'closest_{n}_{family}.csv', {n: coords})
            if actual < best[n]:
                best[n] = actual
                improvements[n] = coords
                save_candidates(args.output / 'verified_improvements.csv', improvements)
            print(f'n={n} {family} {index}: verified side {actual} (estimated {estimate:.12f})', flush=True)

    summary = {'tests': {f'{n}_{family}': len(cases) for (n, family), cases in sorted(results.items())},
               'verified_refits': receipts, 'best': {n: str(side) for n, side in best.items()}}
    (args.output / 'result.json').write_text(json.dumps(summary, indent=2) + '\n', encoding='utf-8')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output', type=Path)
    parser.add_argument('--sizes', type=int, nargs='+', default=(456, 738, 794))
    parser.add_argument('--library', type=Path, default=Path('autoresearch/temp1/pressure.dll'))
    parser.add_argument('--pivots', type=int, default=5)
    parser.add_argument('--iterations', type=int, default=280)
    parser.add_argument('--workers', type=int, default=3)
    parser.add_argument('--finalists', type=int, default=1)
    parser.add_argument('--seed', type=int, default=70161)
    parser.add_argument('--near', action='store_true', help='compress in smaller steps around the incumbent')
    args = parser.parse_args()
    if min(args.pivots, args.iterations, args.workers, args.finalists) < 1:
        parser.error('search budgets must be positive')
    run(args)
