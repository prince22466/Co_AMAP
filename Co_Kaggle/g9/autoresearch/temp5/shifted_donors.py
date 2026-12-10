"""Join translated parts of larger lattice packings along an irregular seam."""

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import csv
from decimal import Decimal
from itertools import product
import json
import math
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree

from local_patch import MARGIN, collides
from autoresearch.common.geometry import save_candidates
from autoresearch.common.polish import decimal_rows, half_extent, normalize, spans
from autoresearch.temp2.packing_sat import select
from autoresearch.temp2.search_gpu import Pressure
from autoresearch.temp4.tighten_roundtrip import evaluate_transports
from autoresearch.temp5.refit import assess, float_side
from autoresearch.temp5.setup import reference, targets


DILATION = 1.0 + 8e-9


def sources(n, target, layouts, lengths, limit):
    k = math.isqrt(n)
    excess = n-k*k
    family = []
    for offset in range(1, 7):
        ideal = (k+offset)**2 + excess
        for variant in (0,-1,1):
            m = ideal+variant
            if m not in layouts:
                continue
            side = float(lengths[m])
            family.append((max(0.,side-offset-target),offset,abs(variant),m))
    likely = [m for _,_,_,m in sorted(family)]
    # Keep the closest two rims as controls as well as numerically denser donors.
    nearby = [m for m in ((k+1)**2+excess, (k+2)**2+excess) if m in layouts]
    return list(dict.fromkeys([*nearby,*likely]))[:limit]


def sites(donor, box, integer_phase):
    pose = normalize(donor)
    pose[:, :2] *= DILATION
    dims = spans(pose)
    dx,dy = np.maximum(0.,dims-box)
    x_options = [0.,dx]
    y_options = [0.,dy]
    if integer_phase:
        x_options.append(DILATION*round(dx))
        y_options.append(DILATION*round(dy))
    candidates = []
    for x,y in product(x_options,y_options):
        shifted=pose.copy()
        shifted[:,:2]-=[x,y]
        half=half_extent(shifted[:,2,None])
        inside=((shifted[:,:2]>=half-1e-11)&(shifted[:,:2]<=box-half+1e-11)).all(axis=1)
        candidates.append(shifted[inside])
    merged=np.vstack(candidates)
    _,indices=np.unique(np.round(merged,9),axis=0,return_index=True)
    return merged[np.sort(indices)],candidates[0]


def solve(library, job):
    n,m,pose,target,published,integer_phase,slack,seconds = job
    box = published - 3e-7
    pool, originals = sites(pose,box,integer_phase)
    if len(pool)<n-1:
        return (n,m,published,integer_phase,slack,len(pool),0,'too_few_sites',0,0,None,None), None, None
    i,j = cKDTree(pool[:,:2]).query_pairs(1.415,output_type='ndarray').T
    masked = collides(pool[i],pool[j],margin=MARGIN-slack)
    chosen,status,cliques,setup,elapsed = select(pool,originals,i[masked],j[masked],n,seconds)
    if chosen is None and cliques>=n-1 and status!='timeout' and slack==0:
        alternate, _, _, _, _ = select(pool,originals,i[masked],j[masked],n-1,min(seconds,1.))
        if alternate is not None:
            return (n,m,published,integer_phase,slack,len(pool),cliques,'one_short',setup,elapsed,None,None), None, alternate
    if chosen is None:
        return (n,m,published,integer_phase,slack,len(pool),cliques,status,setup,elapsed,None,None), None, None
    native = Pressure(library)
    fitted = native.repair(chosen,published,380) if slack else chosen
    returned = native.repair(fitted,target,850) if slack or published > target else fitted
    layouts = []
    for start in (fitted,returned):
        aligned, key = assess(native,start,target)
        side, safe = float_side(aligned)
        if safe is not None:
            layouts.append((side,key,safe))
    if layouts:
        side, (violation,_), fit = min(layouts,key=lambda case:case[0])
    else:
        side, violation, fit = None,None,None
    return (n,m,published,integer_phase,slack,len(pool),cliques,status,setup,elapsed,side,violation), fit, chosen


def run(args):
    _, lengths, layouts = reference()
    specs = {int(row['n']):row for row in targets()}
    jobs = []
    for n,row in specs.items():
        target = float(row['published_side'])
        for m in sources(n,target,layouts,lengths,args.donors):
            pose = np.asarray(layouts[m],dtype=float)
            for expansion, slack in ((0.,0.),(.010,.012)):
                jobs.append((n,m,pose,target,target+expansion,True,slack,args.seconds))
    args.output.mkdir(parents=True,exist_ok=False)
    seed_dir = args.output/'seeds'
    seed_dir.mkdir()
    best = {n:Decimal(row['incumbent_side']) for n,row in specs.items()}
    saved = {}
    tally = {}
    with ProcessPoolExecutor(max_workers=args.workers) as pool, \
            (args.output/'trials.csv').open('x',encoding='utf-8',newline='') as file:
        writer = csv.writer(file,lineterminator='\n')
        writer.writerow(('n','donor','box','integer_phase','slack','sites','cliques','status',
                         'setup_seconds','solve_seconds','estimated_side','target_violation'))
        pending = [pool.submit(solve,args.library.resolve(),job) for job in jobs]
        for count,future in enumerate(as_completed(pending),1):
            row,pose,seed=future.result()
            n,m,_,_,slack,_,_,status,*_ = row
            tally[status] = tally.get(status,0) + 1
            if seed is not None:
                label = 'loose' if slack else 'strict'
                save_candidates(seed_dir/f'n{n}_from{m}_{label}.csv',{len(seed):list(decimal_rows(seed))})
            if pose is not None and row[-2]<float(best[n])-1e-8:
                coords=list(decimal_rows(pose))
                checks=evaluate_transports(n,coords)
                side=checks['decimal']['side']; roundtrip=checks['float64_round_trip']['side']
                if side and roundtrip and max(Decimal(side),Decimal(roundtrip))<best[n]:
                    best[n]=max(Decimal(side),Decimal(roundtrip))
                    saved[n]=coords
                    save_candidates(args.output/'verified_improvements.csv',saved)
                    print(f'n={n}: v20 and round trip accept side {best[n]}',flush=True)
            writer.writerow(row)
            file.flush()
            if count%10 == 0 or count == len(pending):
                print(f'Finished {count}/{len(pending)} shifted-donor solves',flush=True)
    report={'trials':len(jobs),'statuses':tally,'best_side':{n:str(value) for n,value in best.items()}}
    (args.output/'result.json').write_text(json.dumps(report,indent=2)+'\n',encoding='utf-8')


if __name__ == '__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('output',type=Path)
    p.add_argument('--library',type=Path,default=Path('autoresearch/temp1/pressure.dll'))
    p.add_argument('--workers',type=int,default=2)
    p.add_argument('--donors',type=int,default=4)
    p.add_argument('--seconds',type=float,default=3.)
    args=p.parse_args()
    if min(args.workers,args.donors,args.seconds)<=0:
        p.error('Positive search budgets are required')
    run(args)
