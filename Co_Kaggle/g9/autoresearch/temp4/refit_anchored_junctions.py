"""Keep a changed junction in place while the surrounding packing refits."""

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import csv
import json
import math
from pathlib import Path

import numpy as np
from scipy.optimize import minimize

from autoresearch.common.geometry import groups, save_candidates
from autoresearch.common.polish import add_clearance, decimal_rows, normalize, spans, try_step
from autoresearch.common.score_official import verify
from autoresearch.temp2.search_gpu import Pressure, recenter
from autoresearch.temp4.balance_bands import BASELINE, N
from autoresearch.temp4.fit_junction import TARGET, evaluate
from autoresearch.temp4.junction_sweep import AIMS, FAMILIES, PUBLISHED, parent_bank


def anchored_pressure(native, pose, box, anchors, center, radius, angle_radius, iterations):
    start = recenter(pose, box)
    desired = center.copy()
    phase = (desired[:, 2] - start[anchors, 2] + np.pi/4) % (np.pi/2) - np.pi/4
    desired[:, 2] = start[anchors, 2] + phase
    allowances = np.array([radius, radius, angle_radius])
    lower, upper = desired - allowances, desired + allowances
    start[anchors] = np.clip(start[anchors], lower, upper)
    bounds = [(None, None)] * (3 * N)
    for j, index in enumerate(anchors):
        bounds[3*index:3*index+3] = list(zip(lower[j], upper[j], strict=True))
    result = minimize(lambda v: native.objective(v, N, box)[:2], start.ravel(), method='L-BFGS-B',
                      jac=True, bounds=bounds, options={'maxiter': iterations, 'ftol': 1e-16,
                                                        'gtol': 1e-10, 'maxls': 30})
    return result.x.reshape(N, 3)


def anchored_start(library, row, start, anchors, before):
    index, family, aim, anchor_count = row
    native = Pressure(library)
    reference = start[anchors].copy()

    def held(pose, box, position, angle, iterations):
        centers = reference.copy()
        centers[:, :2] += (box-aim)/2
        return anchored_pressure(native, pose, box, anchors, centers, position, angle, iterations)

    warm = held(start, max(aim, before + .018), .040, .055, 430)
    middling = held(warm, TARGET, .070, .085, 620)
    compressed = held(middling, PUBLISHED, .105, .135, 760)
    published = native.repair(compressed, PUBLISHED, 900)
    intermediate = native.repair(middling, TARGET, 900)
    _, (p_max, p_loss) = evaluate(native, published, PUBLISHED)
    _, (t_max, t_loss) = evaluate(native, intermediate, TARGET)

    best_side = math.inf
    optimum = None
    for pose in (published, intermediate):
        safe = add_clearance(pose)
        if safe is not None and max(spans(safe)) < best_side:
            optimum, best_side = safe, float(max(spans(safe)))
    if optimum is not None and best_side < before + .007:
        for trust in (.005, .0025, .001):
            optimum = try_step(normalize(optimum), trust, release_upright=True, method='highs-ipm')
        best_side = float(max(spans(optimum)))
    return (index, family, aim, anchor_count, t_max, t_loss, p_max, p_loss, best_side), optimum


def select(args, source):
    incumbent = np.asarray(dict(groups(BASELINE))[N], dtype=float)
    parents = list(parent_bank(incumbent))
    native = Pressure(args.library.resolve())
    choices = {family: [] for family in FAMILIES}
    receipt = source / 'result.json'
    if receipt.is_file():
        path = source / json.loads(receipt.read_bytes())['refinement_directory'] / 'screen_finalists.npz'
    else:
        path = max(source.glob('refinement*/screen_finalists.npz'), key=lambda p: p.stat().st_mtime_ns)
    with np.load(path) as data:
        for index, pose in zip(data['ids'], data['poses'], strict=True):
            index = int(index)
            phase, parent = divmod(index, len(parents))
            aim_no, family_no = divmod(phase, len(FAMILIES))
            aim = AIMS[aim_no % len(AIMS)]
            base = recenter(parents[parent][1], aim)
            distance = np.linalg.norm(pose[:, :2]-base[:, :2], axis=1)
            turn = np.abs((pose[:, 2]-base[:, 2]+np.pi/4) % (np.pi/2) - np.pi/4)
            anchors = np.flatnonzero((distance > .105) | (turn > .095))
            if not len(anchors):
                continue
            _, (maximum, loss) = evaluate(native, pose, PUBLISHED)
            family = FAMILIES[family_no]
            case = (index, family, aim, len(anchors))
            choices[family].append(((loss, maximum, index), case, pose, anchors))
    ordered = [sorted(options, key=lambda x: x[0]) for options in choices.values()]
    return [(row, pose, anchors) for rank in range(args.count) for options in ordered
            for _, row, pose, anchors in options[rank:rank+1]][:args.count]


def run(args):
    source = args.source
    config = json.loads((source / 'config.json').read_bytes())
    before = float(config['baseline_side'])
    chosen = select(args, source)
    args.output.mkdir(parents=True, exist_ok=False)
    nearest = None
    best = before
    winner = None
    with (ProcessPoolExecutor(max_workers=args.workers) as pool,
          (args.output / 'trials.csv').open('x', newline='', encoding='utf-8') as file):
        writer = csv.writer(file, lineterminator='\n')
        writer.writerow(('id', 'family', 'aim', 'anchors', 'target_violation', 'target_loss',
                         'published_violation', 'published_loss', 'estimated_side', 'verified_side', 'reason'))
        pending = [pool.submit(anchored_start, args.library.resolve(), row, pose, anchors, before)
                   for row, pose, anchors in chosen]
        for finished, future in enumerate(as_completed(pending), 1):
            row, layout = future.result()
            exact = None
            reason = ''
            if layout is not None:
                if nearest is None or (row[-1], row[0]) < nearest[:2]:
                    nearest = row[-1], row[0], layout
                if row[-1] < best + 1e-10:
                    output = list(decimal_rows(layout))
                    _, _, exact, reason = verify((N, output))
                    if exact is not None and float(exact) < best:
                        best, winner = float(exact), exact
                        save_candidates(args.output / 'best_367.csv', {N: output})
                        print(f'Anchored start {row[0]}: v20 side {exact}', flush=True)
            writer.writerow((*row, exact, reason))
            file.flush()
            if finished % 6 == 0 or finished == len(chosen):
                print(f'Anchored refits {finished}/{len(chosen)}', flush=True)
    closest = None
    if nearest is not None:
        _, index, layout = nearest
        rows = list(decimal_rows(layout))
        _, _, exact, reason = verify((N, rows))
        save_candidates(args.output / 'closest_367.csv', {N: rows})
        closest = {'id': index, 'verified_side': exact, 'reason': reason}
    (args.output / 'result.json').write_text(json.dumps({'trials': len(chosen), 'closest': closest,
                                                        'verified_gain_side': winner}, indent=2)+'\n', encoding='utf-8')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('source', type=Path)
    parser.add_argument('output', type=Path)
    parser.add_argument('--library', type=Path, required=True)
    parser.add_argument('--count', type=int, default=18)
    parser.add_argument('--workers', type=int, default=2)
    args = parser.parse_args()
    if min(args.count, args.workers) < 1:
        parser.error('count and worker count must be positive')
    run(args)
