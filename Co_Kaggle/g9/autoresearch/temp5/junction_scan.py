"""Rebuild one-square vacancies in several distinct junctions per target."""

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import csv
from decimal import Decimal
import json
from pathlib import Path

import numpy as np

from autoresearch.common.geometry import save_candidates
from autoresearch.common.polish import decimal_rows, pair_geometry, spans
from autoresearch.temp2.contact_patch import patch
from autoresearch.temp2.insertion_relax import insertions
from autoresearch.temp2.search_gpu import Pressure, recenter
from autoresearch.temp4.tighten_roundtrip import evaluate_transports
from autoresearch.temp5.refit import assess, float_side, load_bank
from autoresearch.temp5.setup import ROOT, targets


def junctions(pose, box, limit):
    # Include the easiest vacancy and spread the other checks along the mixed-angle interface.
    centers = [p[-1] for _, p in insertions(pose, box, 2, spacing=1.5)]
    i, j, _, _, _, _, d, angles, support = pair_geometry(pose, 1.48)
    margin = np.max(abs(d), axis=1) - support
    mixed = (abs(pose[i, 2]) < .06) != (abs(pose[j, 2]) < .06)
    mixed &= (abs(np.sin(2*angles)) > .2) & (margin < .055)
    midpoints = (pose[i[mixed], :2] + pose[j[mixed], :2]) / 2
    for point in sorted(midpoints, key=lambda p:min(p[0],p[1],box-p[0],box-p[1])):
        if all(np.linalg.norm(point-center[:2]) >= 2.8 for center in centers):
            centers.append(np.r_[point, 0.])
        if len(centers) >= limit:
            break
    return centers[:limit]


def solve(library, request):
    n, name, pose, cavity, index, box, target, radius, slack, seconds = request
    job = (n, pose, cavity, index, box, radius, seconds, 3)
    parameters = {} if slack == 0 else {'comparison': pose, 'min_changed': 3, 'interface_slack': slack}
    raw, layout = patch(job, 'sat', 1900, True, **parameters)
    if layout is None:
        return (name, box, slack, *raw), None, None
    native = Pressure(library)
    pose = native.repair(layout, box, 325) if slack else layout
    warm = native.repair(pose, target, 840) if box > target or slack else pose
    results = []
    for candidate in (pose, warm):
        aligned, key = assess(native, candidate, target)
        side, safe = float_side(aligned)
        if safe is not None:
            results.append((side, key, safe))
    best = min(results,key=lambda row:(row[0],row[1])) if results else None
    return (name, box, slack, *raw), best, layout


def run(args):
    specs = {int(row['n']):row for row in targets()}
    jobs = []
    for n, row in specs.items():
        target = float(row['published_side'])
        donors = [(name, pose) for name, pose in load_bank(n, ROOT/'bank')
                  if len(pose)==n-1 and max(spans(pose))<target-2e-6]
        for name, pose in donors[:args.donors]:
            for expansion, slack in ((-4e-7, 0.0), (.014, .037)):
                box = target + expansion
                packed = recenter(pose, box)
                for index, cell in enumerate(junctions(packed, box, args.centers)):
                    radius = 3.2 if index < 2 else 4.0
                    jobs.append((n,name,packed,cell,len(jobs),box,target,radius,slack,args.seconds))
    args.output.mkdir(parents=True, exist_ok=False)
    finalists = args.output/'repair_seeds'
    finalists.mkdir()
    nearest = {}
    winners = {}
    sides = {n:Decimal(row['incumbent_side']) for n,row in specs.items()}
    statuses = {n:{} for n in specs}
    with ProcessPoolExecutor(max_workers=args.workers) as pool, \
            (args.output/'trials.csv').open('x',encoding='utf-8',newline='') as file:
        w = csv.writer(file, lineterminator='\n')
        w.writerow(('seed','box','slack','n','index','radius','local_squares','sites','cliques',
                    'status','setup_seconds','solve_seconds','unrepaired_side','estimated_safe_side','target_violation'))
        pending = [pool.submit(solve,args.library.resolve(),job) for job in jobs]
        for count, future in enumerate(as_completed(pending),1):
            row, choice, raw = future.result()
            n, index = row[3:5]
            status = row[9]
            statuses[n][status] = statuses[n].get(status,0) + 1
            est = None; violation = None
            if raw is not None:
                save_candidates(finalists/f'n{n}_{index:03d}.csv', {n:list(decimal_rows(raw))})
            if choice is not None:
                est, (violation, _), pose = choice
                if n not in nearest or est < nearest[n][0]:
                    nearest[n] = est, pose
                if est < float(sides[n])-1e-8:
                    rows = list(decimal_rows(pose))
                    checks = evaluate_transports(n, rows)
                    decimal, transported = (checks[key]['side'] for key in ('decimal','float64_round_trip'))
                    if decimal and transported and max(Decimal(decimal),Decimal(transported)) < sides[n]:
                        sides[n] = max(Decimal(decimal),Decimal(transported))
                        winners[n] = rows
                        save_candidates(args.output/'verified_improvements.csv',winners)
                        print(f'n={n}: v20 and round trip accept side {sides[n]}',flush=True)
            w.writerow((*row,est,violation))
            file.flush()
            if count%10 == 0 or count == len(pending):
                print(f'Completed {count}/{len(pending)} junction searches',flush=True)
    closest = {}
    for n,(_,pose) in nearest.items():
        rows = list(decimal_rows(pose))
        save_candidates(args.output/f'closest_{n}.csv',{n:rows})
        closest[n] = evaluate_transports(n,rows)
    summary = {'trials':len(jobs),'statuses':statuses,'closest':closest,'verified_best':{n:str(s) for n,s in sides.items()}}
    (args.output/'result.json').write_text(json.dumps(summary,indent=2)+'\n',encoding='utf-8')


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('output', type=Path)
    p.add_argument('--library', type=Path, default=Path('autoresearch/temp1/pressure.dll'))
    p.add_argument('--workers', type=int, default=2)
    p.add_argument('--seconds', type=float, default=2.)
    p.add_argument('--donors', type=int, default=2)
    p.add_argument('--centers', type=int, default=4)
    args = p.parse_args()
    if min(args.workers,args.seconds,args.donors,args.centers) <= 0:
        p.error('Positive search budgets are required')
    run(args)
