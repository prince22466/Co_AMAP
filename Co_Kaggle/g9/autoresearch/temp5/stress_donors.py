"""Open a vacancy at a tilted contact that limits the current side length."""

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import csv
import json
from pathlib import Path

import numpy as np

from autoresearch.common.contact_lp import Contacts
from autoresearch.common.geometry import groups, save_candidates
from autoresearch.common.polish import decimal_rows, normalize
from autoresearch.common.score_official import verify
from autoresearch.temp2.search_gpu import Pressure
from autoresearch.temp5.refit import assess, float_side
from autoresearch.temp5.setup import ROOT, targets


def load_bearing_pairs(pose, count):
    model = Contacts(pose, .09)
    optimum = model.lp(8.)
    if not optimum.success:
        raise RuntimeError(f'Could not solve incumbent fixed-contact LP: {optimum.message}')
    weights = abs(optimum.ineqlin.marginals[:len(model.i)])
    endpoints = []
    pivots = []
    for k in np.argsort(-weights, kind='stable'):
        if not model.off_grid[k] or weights[k] <= 1e-10:
            continue
        i, j = int(model.i[k]), int(model.j[k])
        center = pose[[i,j],:2].mean(axis=0)
        if any(np.linalg.norm(center-cor) < 3.2 for cor in pivots):
            continue
        endpoints.append((i,j,float(weights[k]),center.tolist()))
        pivots.append(center)
        if len(pivots) == count:
            break
    return model.side + float(optimum.fun), endpoints


def make_donor(library, n, pose, pair, removed, target):
    native = Pressure(library)
    warm = native.repair(np.delete(pose,removed,axis=0),target+.014,380)
    final = native.repair(warm,target-7e-7,790)
    _, (violation,loss) = assess(native,final,target)
    options = [float_side(p) for p in (warm,final)]
    est, best = min(options,key=lambda pair:pair[0])
    if best is None:
        return (n,*pair[:3],removed,violation,loss,est,None,'no feasible repair'),None
    coords = list(decimal_rows(normalize(best)))
    _,_,side,reason = verify((n-1,coords))
    row = n,*pair[:3],removed,violation,loss,est,side,reason
    return row,coords if side is not None else None


def run(args):
    base = dict(groups(ROOT/'incumbent.csv'))
    specs = {int(row['n']):row for row in targets()}
    args.output.mkdir(parents=True,exist_ok=False)
    seeds = args.output/'seeds'
    seeds.mkdir()
    diagnostics = {}
    jobs = []
    for n,coords in base.items():
        pose = normalize(np.asarray(coords,dtype=float))
        fixed, pairs = load_bearing_pairs(pose,args.pairs)
        diagnostics[n] = {'estimated_fixed_contact_optimum':fixed,'loaded_contacts':pairs}
        chosen = set()
        for pair in pairs:
            for dropped in pair[:2]:
                if dropped not in chosen:
                    jobs.append((n,pose,pair,dropped,float(specs[n]['published_side'])))
                    chosen.add(dropped)
    (args.output/'contacts.json').write_text(json.dumps(diagnostics,indent=2)+'\n',encoding='utf-8')
    reports = {n:[] for n in specs}
    with ProcessPoolExecutor(max_workers=args.workers) as pool, \
            (args.output/'trials.csv').open('x',encoding='utf-8',newline='') as file:
        writer=csv.writer(file,lineterminator='\n')
        writer.writerow(('n','contact_a','contact_b','dual_weight','removed','violation','loss',
                         'estimated_side','verified_side','reason'))
        pending=[pool.submit(make_donor,args.library.resolve(),*job) for job in jobs]
        for count,future in enumerate(as_completed(pending),1):
            row,coords=future.result()
            n=row[0]; removed=row[4]; side=row[-2]
            writer.writerow(row)
            file.flush()
            if coords is not None:
                path=seeds/f'n{n}_drop_{removed}.csv'
                save_candidates(path,{n-1:coords})
                reports[n].append({'side':side,'path':path.as_posix(), 'removed':removed})
            if count%5==0 or count==len(pending):
                print(f'Finished {count}/{len(pending)} stress-guided ejections',flush=True)
    (args.output/'result.json').write_text(json.dumps(reports,indent=2)+'\n',encoding='utf-8')


if __name__ == '__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('output',type=Path)
    p.add_argument('--library',type=Path,default=Path('autoresearch/temp1/pressure.dll'))
    p.add_argument('--workers',type=int,default=2)
    p.add_argument('--pairs',type=int,default=3)
    args=p.parse_args()
    if min(args.workers,args.pairs)<1:
        p.error('Positive search budgets are required')
    run(args)
