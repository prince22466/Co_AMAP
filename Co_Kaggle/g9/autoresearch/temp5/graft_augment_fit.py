"""Restore locally grafted square layouts to exact separation."""

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import csv
from decimal import Decimal
import json
from pathlib import Path
from time import perf_counter

import numpy as np
from scipy.spatial import cKDTree

from autoresearch.common.geometry import save_candidates
from autoresearch.common.polish import decimal_rows, pair_geometry
from autoresearch.temp4.tighten_roundtrip import evaluate_transports
from autoresearch.temp5.coupled_ejections import controls_for_fit, linear_fit, quality, settle
from autoresearch.temp5.grow_insertions import MixedPressure
from autoresearch.temp5.refit import float_side, refine
from autoresearch.temp5.seam_refill import load
from autoresearch.temp5.setup import ROOT, targets


def obstacles(pose):
    i,j,*_,dot,_,support = pair_geometry(pose,1.42)
    overlaps = support-np.max(abs(dot),axis=1)
    hits = overlaps>3e-7
    depths = np.zeros(len(pose))
    np.maximum.at(depths,i[hits],overlaps[hits])
    np.maximum.at(depths,j[hits],overlaps[hits])
    return depths


def repair(job):
    n,index,source,start,target,mode,library = job
    clock = perf_counter()
    native = MixedPressure(library)
    depths = obstacles(start)
    chosen = np.flatnonzero(depths>0.)
    if not len(chosen):
        value,safe = float_side(start)
        error,energy = quality(native,start,target)
        return (n,index,source,mode,0,0.,error,energy,value,[],perf_counter()-clock),start,safe
    order = np.r_[np.flatnonzero(depths==0.),chosen]
    raw = start[order]
    candidate = raw.copy()
    distance = cKDTree(raw[-len(chosen):,:2]).query(raw[:,:2],p=np.inf)[0]
    rng = np.random.default_rng(814751+n*41+index*17)
    trace = []
    unit_depth = float(np.max(depths))
    current = quality(native,candidate,target)
    for radius,margin in ((1.38,.009),(2.65,.004),(4.1,.001),(6.7,0.)):
        movable = distance<radius
        box = target+margin
        if mode=='grow':
            tail = np.minimum(.19,depths[chosen]*1.18)
            new = candidate.copy()
            for shrink in (1.,.72,.42,.18,0.):
                new = settle(native,new,box,movable,1.-shrink*tail,65)
            if quality(native,new,target)<current:
                candidate = new
        candidate,local = linear_fit(native,candidate,box,movable,8,rng)
        current = quality(native,candidate,target)
        trace.append((radius,int(movable.sum()),margin,local[0],current[0]))
        if current[0]<7e-9:
            break
    length,safe = float_side(candidate)
    return (n,index,source,mode,len(chosen),unit_depth,*current,length,trace,perf_counter()-clock),candidate,safe


def run(args):
    specs = {int(row['n']):row for row in targets()}
    best = {n:Decimal(specs[n]['incumbent_side']) for n in args.sizes}
    target = {n:float(specs[n]['published_side'])-3e-7 for n in args.sizes}
    library = args.mixed.resolve()
    controls_for_fit(args.pressure.resolve())
    jobs = []
    for n in args.sizes:
        for _,source,pose in list(load(args.input/f'rows_{n}.txt'))[:args.limit]:
            for mode in ('linear','grow'):
                jobs.append((n,len(jobs),source,pose,target[n],mode,library))
    args.output.mkdir(parents=True,exist_ok=False)
    history = {n:[] for n in args.sizes}
    checked = []
    gains = {}

    def save(n,index,pose,stage):
        rows = list(decimal_rows(pose))
        checks = evaluate_transports(n,rows)
        checked.append(dict(n=n,index=index,stage=stage,checks=checks))
        sides = [r['side'] for r in checks.values()]
        if all(sides):
            length = max(map(Decimal,sides))
            save_candidates(args.output/f'closest_{n}_{stage}_{index}.csv',{n:rows})
            if length<best[n]:
                best[n]=length
                gains[n]=rows
                save_candidates(args.output/'verified_improvements.csv',gains)
                print(f'n={n}: verified {length}',flush=True)

    with ProcessPoolExecutor(max_workers=args.workers) as pool, \
            (args.output/'trials.csv').open('x',encoding='utf-8',newline='') as stream:
        writer = csv.writer(stream,lineterminator='\n')
        writer.writerow(('n','index','source','mode','conflicting_tiles','start_penetration','violation',
                         'energy','side_estimate','trace','seconds'))
        for i,future in enumerate(as_completed([pool.submit(repair,job) for job in jobs]),1):
            row,pose,safe = future.result()
            writer.writerow(row)
            stream.flush()
            history[row[0]].append((row,pose,safe))
            if i%6==0 or i==len(jobs):
                print(f'Completed {i}/{len(jobs)} local graft repairs',flush=True)
        pending = {}
        for n,batch in history.items():
            chosen = sorted(batch,key=lambda s:(s[0][8],s[0][6],s[0][7]))[:args.deep]
            for row,pose,safe in chosen:
                if safe is not None:
                    save(n,row[1],safe,'local')
                future = pool.submit(refine,library,(n,row[2],row[1]),pose,target[n],float(best[n]))
                pending[future] = n,row[1]
        for future in as_completed(pending):
            n,index = pending[future]
            detail,pose,_ = future.result()
            if pose is not None:
                save(n,index,pose,'refit')
            else:
                checked.append(dict(n=n,index=index,stage='refit',checks=None,violation=detail[3]))
    (args.output/'result.json').write_text(json.dumps(dict(local_repairs=len(jobs),refits=len(pending),checked=checked,
        best={n:str(v) for n,v in best.items()}),indent=2)+'\n',encoding='utf-8')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('input',type=Path)
    parser.add_argument('output',type=Path)
    parser.add_argument('--sizes',nargs='+',choices=(456,738,794),type=int,default=[456,738,794])
    parser.add_argument('--limit',type=int,default=5)
    parser.add_argument('--deep',type=int,default=3)
    parser.add_argument('--workers',type=int,default=3)
    parser.add_argument('--pressure',type=Path,default=ROOT.parent/'temp1'/'pressure.dll')
    parser.add_argument('--mixed',type=Path,default=ROOT/'grow_energy.dll')
    args = parser.parse_args()
    if min(args.limit,args.deep,args.workers)<1:
        parser.error('Use positive repair budgets')
    run(args)
