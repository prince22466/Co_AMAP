"""Use shifted larger-donor tiles only at a seam of a feasible predecessor."""

import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor, as_completed
import csv
from decimal import Decimal
import json
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree

from local_patch import MARGIN, collides, vacant
from autoresearch.common.geometry import groups, save_candidates
from autoresearch.common.polish import decimal_rows, half_extent
from autoresearch.temp2.packing_sat import select
from autoresearch.temp2.search_gpu import Pressure, recenter
from autoresearch.temp4.tighten_roundtrip import evaluate_transports
from autoresearch.temp5.junction_scan import junctions
from autoresearch.temp5.refit import assess, float_side
from autoresearch.temp5.setup import ROOT, reference, targets
from autoresearch.temp5.shifted_donors import sites, sources


def phase_alignment(seed, donor):
    def phase(pose):
        aligned = pose[np.abs(pose[:,2]) < .02, :2]
        if not len(aligned):
            return np.zeros(2)
        wavelength = np.exp(2j*np.pi*aligned).mean(axis=0)
        return np.angle(wavelength)/(2*np.pi)

    delta = (phase(seed)-phase(donor)+.5) % 1 - .5
    return delta


def solve(library, req):
    n, index, box, target, center, radius, room, pose, pool, seconds = req
    inside = (np.abs(pose[:,:2]-center)<=radius).all(axis=1)
    local, fixed = pose[inside], pose[~inside]
    options = pool[(np.abs(pool[:,:2]-center)<=radius).all(axis=1)]
    sites = np.vstack((local,options))
    _, indices = np.unique(np.round(sites,8),axis=0,return_index=True)
    sites = sites[np.sort(indices)]
    sites = sites[vacant(sites,fixed,margin=MARGIN-room)]
    needed = len(local)+1
    if len(sites)<needed:
        return (n,index,box,radius,room,len(local),len(sites),0,'too_few_sites',0.,0.,None,None),None,None
    i,j = cKDTree(sites[:,:2]).query_pairs(1.415,output_type='ndarray').T
    edges = collides(sites[i],sites[j],margin=MARGIN)
    selected,status,cliques,setup,elapsed = select(sites,local,i[edges],j[edges],needed,seconds)
    if selected is None:
        return (n,index,box,radius,room,len(local),len(sites),cliques,status,setup,elapsed,None,None),None,None
    raw = np.vstack((fixed,selected))
    native = Pressure(library)
    repaired = native.repair(raw,box,400) if room else raw
    compressed = native.repair(repaired,target,950) if room else repaired
    scored = []
    for candidate in (repaired,compressed):
        placed, (violation,_) = assess(native,candidate,target)
        side,safe = float_side(placed)
        if safe is not None:
            scored.append((side,violation,safe))
    est,violation,best = min(scored,key=lambda x:x[0]) if scored else (None,None,None)
    return (n,index,box,radius,room,len(local),len(sites),cliques,status,setup,elapsed,est,violation),best,raw


def run(args):
    _, lengths, layouts = reference()
    predecessors = dict(groups(ROOT/'predecessors.csv'))
    specs = {int(row['n']):row for row in targets()}
    jobs = []
    donor_map = {}
    for n,row in specs.items():
        goal = float(row['published_side'])
        donor_map[n] = sources(n,goal,layouts,lengths,args.donors)
        for box, room in ((goal-3e-7, 0.),(goal+.008, .016)):
            pose = np.asarray(predecessors[n-1],dtype=float)
            pose[:,:2] *= 1+7e-9
            pose = recenter(pose,box)
            pool = []
            for m in donor_map[n]:
                candidate,_ = sites(np.asarray(layouts[m],dtype=float),box,True)
                delta = phase_alignment(pose,candidate)
                for shift in (np.zeros(2),delta):
                    aligned = candidate.copy()
                    aligned[:,:2]+=shift
                    half = half_extent(aligned[:,2,None])
                    keep = ((aligned[:,:2]>=half)&(aligned[:,:2]<=box-half)).all(axis=1)
                    pool.append(aligned[keep])
            pool = np.vstack(pool)
            for location in junctions(pose,box,args.centers):
                for radius in (2.65, 3.8):
                    jobs.append((n,len(jobs),box,goal,location[:2],radius,room,pose,pool,args.seconds))

    args.output.mkdir(parents=True,exist_ok=False)
    seeds = args.output/'seeds'
    seeds.mkdir()
    winning = {}
    accepted = {n:Decimal(row['incumbent_side']) for n,row in specs.items()}
    stats = Counter()
    with ProcessPoolExecutor(max_workers=args.workers) as pool, \
            (args.output/'trials.csv').open('x',encoding='utf-8',newline='') as file:
        writer = csv.writer(file,lineterminator='\n')
        writer.writerow(('n','index','box','radius','interface_slack','local','sites','cliques',
                         'status','setup_seconds','solve_seconds','estimated_side','target_violation'))
        pending = [pool.submit(solve,args.library.resolve(),job) for job in jobs]
        for done, future in enumerate(as_completed(pending),1):
            row,pose,raw = future.result()
            n,index = row[:2]
            stats[row[8]] += 1
            if raw is not None:
                save_candidates(seeds/f'n{n}_{index:03d}.csv',{n:list(decimal_rows(raw))})
            if pose is not None and row[-2]<float(accepted[n])-1e-8:
                coords=list(decimal_rows(pose))
                checks=evaluate_transports(n,coords)
                sides=[checks[key]['side'] for key in ('decimal','float64_round_trip')]
                if all(sides) and max(map(Decimal,sides))<accepted[n]:
                    accepted[n]=max(map(Decimal,sides))
                    winning[n]=coords
                    save_candidates(args.output/'verified_improvements.csv',winning)
                    print(f'n={n}: v20 and round trip accept side {accepted[n]}',flush=True)
            writer.writerow(row)
            file.flush()
            if done%10 == 0 or done == len(pending):
                print(f'Finished {done}/{len(pending)} localized shifted joins',flush=True)
    result={'trials':len(jobs),'statuses':dict(stats),'sources':donor_map,
            'verified_best':{n:str(value) for n,value in accepted.items()}}
    (args.output/'result.json').write_text(json.dumps(result,indent=2)+'\n',encoding='utf-8')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output',type=Path)
    parser.add_argument('--library',type=Path,default=Path('autoresearch/temp1/pressure.dll'))
    parser.add_argument('--workers',type=int,default=3)
    parser.add_argument('--donors',type=int,default=3)
    parser.add_argument('--centers',type=int,default=3)
    parser.add_argument('--seconds',type=float,default=2.)
    args=parser.parse_args()
    if min(args.workers,args.donors,args.centers,args.seconds)<=0:
        parser.error('Positive search budgets are required')
    run(args)
