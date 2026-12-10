"""Tighten the centers of a decimal packing while preserving its rotations."""

import argparse
from decimal import Decimal
import json
from pathlib import Path
import warnings

import mpmath as mp
import numpy as np
from scipy.optimize import OptimizeWarning, linprog
from scipy.sparse import coo_matrix
from scipy.spatial import cKDTree

from autoresearch.common.geometry import groups, save_candidates
from autoresearch.common.score_official import file_hash, verify


STEP = '1e-15'
CLEARANCE = '1e-21'
SEARCH_RADIUS = 1.43


def near_contacts(points, axes):
    centers = np.array([(float(x), float(y)) for x, y, _ in points])
    pairs = cKDTree(centers).query_pairs(SEARCH_RADIUS, output_type='ndarray')
    distances = []
    for i, j in pairs.tolist():
        x, y, a = points[i]
        xj, yj, aj = points[j]
        dx, dy = xj - x, yj - y
        values = []
        for c, s in (axes[i], axes[j]):
            for u, v in ((c, s), (-s, c)):
                projection = u*dx + v*dy
                values.append((projection, u, v) if projection >= 0 else (-projection, -u, -v))
        distance, u, v = max(values, key=lambda value: value[0])
        angle = aj-a
        required = (1 + abs(mp.cos(angle)) + abs(mp.sin(angle))) / 2
        distances.append((i, j, u, v, distance, distance-required))
    return distances


def tighten_centers(points, axes, contacts, trust, *, pair_clearance=CLEARANCE):
    n = len(points)
    half_extents = [(abs(c)+abs(s))/2 for c, s in axes]
    low = [min(site[k]-h for site, h in zip(points, half_extents, strict=True)) for k in range(2)]
    length = max(max(site[k]+h for site, h in zip(points, half_extents, strict=True))-low[k]
                 for k in range(2))
    centered = [(x-low[0], y-low[1], a) for x, y, a in points]
    step = mp.mpf(STEP)
    clearance = mp.mpf(pair_clearance)
    mr, mc, mv, rhs = [], [], [], []

    def constraint(columns, coefficients, room):
        mr.extend([len(rhs)]*len(columns))
        mc.extend(columns)
        mv.extend(map(float, coefficients))
        rhs.append(float((room-clearance)/step))

    for i, j, u, v, _, gap in contacts:
        if gap <= 3*trust:
            constraint((2*i, 2*i+1, 2*j, 2*j+1), (u, v, -u, -v), gap)
    for i, (site, extent) in enumerate(zip(centered, half_extents, strict=True)):
        for axis in range(2):
            lower_room = site[axis] - extent
            upper_room = length - site[axis] - extent
            if lower_room <= trust:
                constraint((2*i+axis,), (-1,), lower_room)
            if upper_room <= 2*trust:
                constraint((2*i+axis, 2*n), (1, -1), upper_room)

    matrix = coo_matrix((mv, (mr, mc)), shape=(len(rhs), 2*n+1)).tocsc()
    cost = np.zeros(2*n+1)
    cost[-1] = 1
    limit = float(trust/step)
    with warnings.catch_warnings():
        warnings.filterwarnings('ignore', category=OptimizeWarning, message='Unrecognized options.*')
        result = linprog(cost, A_ub=matrix, b_ub=rhs, bounds=(-limit, limit), method='highs-ds',
                         options={'primal_feasibility_tolerance': 1e-9, 'threads': 1})
    if not result.success:
        raise RuntimeError(result.message)
    delta = [mp.mpf(repr(float(x)))*step for x in result.x]
    return [(x+delta[2*i], y+delta[2*i+1], a) for i, (x, y, a) in enumerate(centered)], len(rhs)


def decimal_coordinates(points, source_rows):
    return [(mp.nstr(x, 70), mp.nstr(y, 70), raw[2])
            for (x, y, _), raw in zip(points, source_rows, strict=True)]


def run(args):
    original = dict(groups(args.source))[args.n]
    _, previous_score, previous_side, reason = verify((args.n, original))
    if previous_side is None:
        raise ValueError(f'The source failed v20 verification: {reason}')
    args.output.mkdir(parents=True, exist_ok=False)
    with mp.workdps(80):
        points = [tuple(map(mp.mpf, row)) for row in original]
        axes = [(mp.cos(a), mp.sin(a)) for _, _, a in points]
        contacts = near_contacts(points, axes)
        shrink = min((gap/distance for *_, distance, gap in contacts), default=mp.mpf(0))
        best_side, best_rows, best_score = previous_side, original, previous_score
        trials = []

        def verify_candidate(label, candidate, constraints=None):
            nonlocal best_side, best_rows, best_score
            rows = decimal_coordinates(candidate, original)
            serialized = [tuple(map(mp.mpf, row)) for row in rows]
            min_gap = min(g for *_, g in near_contacts(serialized, axes))
            _, score, side, why = verify((args.n, rows))
            if min_gap <= 0 and side is not None:
                raise ValueError('The interval verifier disagrees with the geometric clearance check')
            trial = {'method': label, 'v20_side': side, 'v20_reason': why, 'score': score,
                     'near_contact_min_gap': mp.nstr(min_gap, 25), 'lp_constraints': constraints}
            trials.append(trial)
            if side is not None and Decimal(side) < Decimal(best_side):
                best_side, best_rows, best_score = side, rows, score
            print(f'{label}: {side or why}', flush=True)

        if shrink > 0:
            factor = 1 - mp.mpf('.95')*shrink
            verify_candidate('uniform center contraction', [(factor*x, factor*y, a) for x, y, a in points])
        for limit in ('2e-13', '2e-12', '2e-11'):
            candidate, constraints = tighten_centers(points, axes, contacts, mp.mpf(limit))
            verify_candidate(f'fixed-angle LP (center trust {limit})', candidate, constraints)

    candidate_path = args.output / 'best_367.csv'
    save_candidates(candidate_path, {args.n: best_rows})
    reloaded = dict(groups(candidate_path))[args.n]
    assert reloaded == best_rows and verify((args.n, reloaded))[2] == best_side
    summary = {'n': args.n, 'source': args.source.as_posix(), 'source_sha256': file_hash(args.source),
               'verified_source_side': previous_side, 'target': args.target,
               'best_v20_side': best_side, 'best_score': best_score, 'prior_score': previous_score,
               'side_improvement': str(Decimal(previous_side)-Decimal(best_side)),
               'strict_target_met': Decimal(best_side) < Decimal(args.target),
               'candidate_csv': candidate_path.as_posix(), 'candidate_sha256': file_hash(candidate_path),
               'trials': trials}
    (args.output / 'result.json').write_text(json.dumps(summary, indent=2)+'\n', encoding='utf-8')
    print(json.dumps(summary), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('source', type=Path)
    parser.add_argument('output', type=Path)
    parser.add_argument('--n', type=int, default=367)
    parser.add_argument('--target', default='19.681510828511396')
    run(parser.parse_args())
