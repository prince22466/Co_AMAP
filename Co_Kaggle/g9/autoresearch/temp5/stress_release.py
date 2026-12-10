"""Shrink and restore squares on the contacts carrying the box constraint."""

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import csv
from decimal import Decimal
import json
from pathlib import Path
from time import perf_counter

import numpy as np

from autoresearch.common.geometry import groups, save_candidates
from autoresearch.common.polish import decimal_rows, normalize
from autoresearch.temp2.search_gpu import recenter
from autoresearch.temp4.tighten_roundtrip import evaluate_transports
from autoresearch.temp5.grow_insertions import MixedPressure, objective_control
from autoresearch.temp5.refit import assess, float_side, refine
from autoresearch.temp5.setup import ROOT, targets
from autoresearch.temp5.stress_donors import load_bearing_pairs


def release(job):
    n,index,pair,depth,direction,alternate,base,target,before,library = job
    native = MixedPressure(library)
    clock = perf_counter()
    removed = list(pair[:2])
    order = np.r_[np.delete(np.arange(n),removed),removed]
    shifted = recenter(base[order],before+.007)
    delta = shifted[-1,:2]-shifted[-2,:2]
    tangent = direction * np.array([-delta[1],delta[0]]) / np.linalg.norm(delta)
    drift = np.linspace(.20,.58,2)[:,None] if alternate else np.array([-.34,.34])[:,None]
    shifted[-2:,:2] += drift * depth * tangent
    shifted[-2:,2] += direction * depth * np.array([-.36,.36])
    for progress in np.linspace(0.,1.,11):
        left, right = (progress,np.sqrt(progress)) if alternate else (progress,progress**1.7)
        sizes = np.array([1-depth*(1-left),1-.76*depth*(1-right)])
        box = target + (before+.007-target)*(1-progress)**1.7
        shifted = native.settle(shifted,sizes,box,125 if progress<1 else 260)
    shifted = native.repair(shifted,target,760)
    shifted,(violation,loss) = assess(native,shifted,target)
    side,_ = float_side(shifted)
    row = n,index,*removed,pair[2],depth,direction,alternate,violation,loss,side,perf_counter()-clock
    return row,shifted


def run(args):
    specs = {int(row['n']):row for row in targets()}
    chosen = set(args.sizes or specs)
    if chosen-specs.keys():
        raise ValueError('Select sizes from the Temp 5 targets')
    originals = dict(groups(ROOT/'incumbent.csv'))
    library = args.library.resolve()
    objective_control(MixedPressure(library))
    jobs = []
    for n in sorted(chosen):
        before = float(specs[n]['incumbent_side'])
        target = float(specs[n]['published_side'])
        base = normalize(np.asarray(originals[n],dtype=float))
        _,pairs = load_bearing_pairs(base,args.pairs)
        for pair in pairs:
            for depth in (.14,.28,.44):
                for direction in (-1,1):
                    for alternate in (False,True):
                        jobs.append((n,len(jobs),pair,depth,direction,alternate,base,target,before,library))
    args.output.mkdir(parents=True,exist_ok=False)
    screened = {n:[] for n in chosen}
    best = {n:Decimal(specs[n]['incumbent_side']) for n in chosen}
    champions = {}
    verified = []
    with ProcessPoolExecutor(max_workers=args.workers) as pool, \
            (args.output/'trials.csv').open('x',encoding='utf-8',newline='') as file:
        writer = csv.writer(file,lineterminator='\n')
        writer.writerow(('n','index','tile_a','tile_b','dual_weight','depth','direction','alternate',
                         'violation','loss','side_estimate','seconds'))
        pending = [pool.submit(release,job) for job in jobs]
        for i,future in enumerate(as_completed(pending),1):
            row,pose = future.result()
            screened[row[0]].append((row,pose))
            writer.writerow(row)
            file.flush()
            if i%18==0 or i==len(jobs):
                print(f'Finished {i}/{len(jobs)} stress-release starts',flush=True)

        pending = []
        for n,results in screened.items():
            selected = sorted(results,key=lambda record:(record[0][10],record[0][8],record[0][9]))[:args.finalists]
            row = specs[n]
            for trial,pose in selected:
                label = (n,'stress_release',trial[1])
                pending.append(pool.submit(refine,library,label,pose,float(row['published_side']),
                                           float(row['incumbent_side'])))
        for future in as_completed(pending):
            data,safe,_ = future.result()
            n,_,index,violation,loss,side,_ = data
            record = {'n':n,'index':index,'violation':violation,'loss':loss,
                      'side_estimate':side if np.isfinite(side) else None}
            if safe is not None:
                coords = list(decimal_rows(safe))
                checks = evaluate_transports(n,coords)
                record['checks'] = checks
                values = [checks[k]['side'] for k in ('decimal','float64_round_trip')]
                if all(values):
                    accepted = max(map(Decimal,values))
                    save_candidates(args.output/f'closest_{n}_{index}.csv',{n:coords})
                    if accepted < best[n]:
                        best[n] = accepted
                        champions[n] = coords
                        save_candidates(args.output/'verified_improvements.csv',champions)
                        print(f'n={n}: v20 and round trip accept side {accepted}',flush=True)
            verified.append(record)
    result = {'starts':len(jobs),'checked_refits':verified,'best_side':{n:str(side) for n,side in best.items()}}
    (args.output/'result.json').write_text(json.dumps(result,indent=2)+'\n',encoding='utf-8')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output',type=Path)
    parser.add_argument('--library',type=Path,default=ROOT/'grow_energy.dll')
    parser.add_argument('--sizes',nargs='+',type=int)
    parser.add_argument('--workers',type=int,default=4)
    parser.add_argument('--pairs',type=int,default=3)
    parser.add_argument('--finalists',type=int,default=3)
    args = parser.parse_args()
    if min(args.workers,args.pairs,args.finalists)<1:
        parser.error('Positive search budgets are required')
    run(args)
