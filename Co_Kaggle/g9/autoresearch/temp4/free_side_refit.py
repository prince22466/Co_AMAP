"""Optimize the enclosing side and square coordinates together on restart finalists."""

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import csv
import json
import math
from pathlib import Path

import numpy as np
from scipy.optimize import minimize

from autoresearch.common.geometry import save_candidates
from autoresearch.common.polish import add_clearance, decimal_rows, half_extent, normalize, spans, try_step
from autoresearch.common.score_official import verify
from autoresearch.temp2.search_gpu import Pressure, recenter
from autoresearch.temp4.fit_junction import N, TARGET, evaluate


PENALTIES = ((.009, .003, .0008, .00012, .000014), (.065, .018, .0035, .00045, .000038))
SIDE_SCALE = 8.0


def objective(native, state, slope):
    side = TARGET + state[-1] / SIDE_SCALE
    coords = state[:-1]
    pose = coords.reshape(N, 3)
    energy, grad, _ = native.objective(coords, N, side)
    outer = pose[:, :2] + half_extent(pose[:, 2, None])
    overhang = np.maximum(outer - side, 0).sum()
    return energy + slope * (side - TARGET), np.r_[grad, (slope - 2*overhang) / SIDE_SCALE]


def fit(library, index, mode, pose, before):
    native = Pressure(library)
    initial = float(max(spans(pose)))
    side = max(TARGET, initial)
    x = np.r_[recenter(pose, side).ravel(), SIDE_SCALE * (side - TARGET)]
    bounds = [(None, None)] * (3 * N) + [(SIDE_SCALE * (19.64 - TARGET), SIDE_SCALE * .32)]
    optimum = None
    best_side = math.inf
    residual = math.inf
    loss = math.inf
    iterations = 0
    for penalty in PENALTIES[mode]:
        result = minimize(lambda state: objective(native, state, penalty), x, method='L-BFGS-B', jac=True,
                          bounds=bounds, options={'maxiter': 510, 'ftol': 1e-16, 'gtol': 1e-10, 'maxls': 30})
        iterations += result.nit
        x = result.x
        solved = x[:-1].reshape(N, 3)
        _, score = evaluate(native, solved, TARGET)
        residual, loss = min((residual, loss), score)
        safe = add_clearance(solved)
        if safe is not None:
            length = float(max(spans(safe)))
            if length < best_side:
                optimum, best_side = safe, length
    if optimum is not None and best_side < before + .005:
        for trust in (.004, .0014):
            optimum = try_step(normalize(optimum), trust, release_upright=True, method='highs-ipm')
        best_side = float(max(spans(optimum)))
    return (index, mode, initial, iterations, residual, loss, best_side), optimum


def run(args):
    config = json.loads((args.source / 'config.json').read_bytes())
    before = float(config['baseline_side'])
    with np.load(args.source / 'screen_finalists.npz') as data:
        seeds = dict(zip(data['ids'], data['poses'], strict=True))
    with (args.source / 'refit_trials.csv').open(newline='', encoding='utf-8') as file:
        rows = list(csv.DictReader(file))
    key = lambda row: (float(row['max_violation']), float(row['loss']), int(row['id']))
    sorted_rows = sorted(rows, key=key)
    chosen = []
    for family in config['families']:
        for aim in config['aims']:
            winner = next((r for r in sorted_rows if r['family'] == family and float(r['aim']) == aim), None)
            if winner is not None:
                chosen.append(int(winner['id']))
    chosen.extend(int(r['id']) for r in sorted_rows if int(r['id']) not in chosen)
    args.output.mkdir(parents=True, exist_ok=False)
    jobs = [(i, mode) for i in chosen[:args.seeds] for mode in range(len(PENALTIES))]
    closests = []
    best = before
    best_exact = None
    library = args.library.resolve()
    with (ProcessPoolExecutor(max_workers=args.workers) as pool,
          (args.output / 'trials.csv').open('x', newline='', encoding='utf-8') as file):
        writer = csv.writer(file, lineterminator='\n')
        writer.writerow(('id', 'mode', 'initial_side', 'iterations', 'max_violation', 'loss', 'estimated_side',
                         'verified_side', 'verification'))
        work = [pool.submit(fit, library, i, mode, seeds[i], before) for i, mode in jobs]
        for complete, future in enumerate(as_completed(work), 1):
            row, pose = future.result()
            exact = None
            reason = ''
            if pose is not None and row[-1] < best + 1e-10:
                coords = list(decimal_rows(pose))
                _, _, exact, reason = verify((N, coords))
                if exact is not None and float(exact) < best:
                    best, best_exact = float(exact), exact
                    save_candidates(args.output / 'best_367.csv', {N: coords})
                    print(f'Free-side start {row[0]}: v20 side {exact}', flush=True)
            if pose is not None:
                closests.append((row[-1], int(row[0]), row[1], pose))
            writer.writerow((*row, exact, reason))
            file.flush()
            if complete % 8 == 0 or complete == len(jobs):
                print(f'Free-side refits {complete}/{len(jobs)}', flush=True)

    closest = None
    if closests:
        span, index, mode, pose = min(closests, key=lambda x: x[:3])
        coords = list(decimal_rows(pose))
        _, _, exact, reason = verify((N, coords))
        save_candidates(args.output / 'closest_367.csv', {N: coords})
        closest = {'id': index, 'mode': mode, 'estimated_side': span, 'verified_side': exact, 'reason': reason}
    (args.output / 'result.json').write_text(json.dumps({'source': str(args.source), 'trials': len(jobs),
                                                        'baseline_side': config['baseline_side'],
                                                        'verified_gain_side': best_exact, 'closest': closest},
                                                       indent=2) + '\n', encoding='utf-8')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('source', type=Path)
    parser.add_argument('output', type=Path)
    parser.add_argument('--library', type=Path, required=True)
    parser.add_argument('--seeds', type=int, default=24)
    parser.add_argument('--workers', type=int, default=2)
    args = parser.parse_args()
    if min(args.seeds, args.workers) < 1:
        parser.error('seed count and worker count must be positive')
    run(args)
