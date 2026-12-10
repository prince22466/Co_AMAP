"""Restore unit sizes while redistributing a fixed local area deficit."""

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from decimal import Decimal
import json
from pathlib import Path
from time import perf_counter

import numpy as np
from scipy.optimize import minimize
from scipy.spatial import cKDTree

from autoresearch.common.geometry import save_candidates
from autoresearch.common.polish import decimal_rows
from autoresearch.temp4.tighten_roundtrip import evaluate_transports
from autoresearch.temp5.balanced_sizes import SizePressure
from autoresearch.temp5.refit import assess, float_side, refine
from autoresearch.temp5.setup import ROOT, targets


def project_deficit(raw,total,cap):
    steps = np.sort(np.r_[raw-cap,raw])
    mass = np.clip(raw[None,:]-steps[:,None],0.,cap).sum(axis=1)
    right = min(len(steps)-1,max(1,np.searchsorted(-mass,-total,side='right')))
    left = right-1
    drop = mass[left]-mass[right]
    phase = (mass[left]-total)/drop if drop>0. else 0.
    levels = np.clip(raw-(steps[left]+phase*(steps[right]-steps[left])),0.,cap)
    return levels,(levels>1e-10)&(levels<cap-1e-10)


def stage(native,pose,sized,original_deficit,previous_deficit,movable,box,remaining,iterations,redistribute):
    current = pose.copy()
    count = 3*int(movable.sum())
    total = float((original_deficit*remaining).sum())
    cap = min(.67,max(float(original_deficit.max())*1.20,total/len(sized)*1.25))
    planned = original_deficit*remaining
    seed = current[movable].ravel()
    use_sizes = redistribute and total>1e-10
    if use_sizes:
        seed = np.r_[seed,previous_deficit]
    sizes = np.ones(len(current))
    area = planned

    def objective(raw):
        current[movable] = raw[:count].reshape(-1,3)
        deficit,free = project_deficit(raw[count:],total,cap) if use_sizes else (planned,None)
        sizes[sized] = np.sqrt(1.-deficit)
        energy,force,load,_ = native.evaluate(current.ravel(),sizes,box)
        movement = force.reshape(-1,3)[movable].ravel()
        if not use_sizes:
            return energy,movement
        change = deficit-planned
        partial = -.5*load[sized]/sizes[sized]+.0015*change
        dual = np.zeros(len(sized))
        if free.any():
            dual[free] = partial[free]-partial[free].mean()
        return energy+.00075*float(change@change),np.r_[movement,dual]

    result = minimize(objective,seed,method='L-BFGS-B',jac=True,
                      options={'maxiter':iterations,'gtol':3e-10,'ftol':1e-16,'maxls':32})
    current[movable] = result.x[:count].reshape(-1,3)
    if use_sizes:
        area,_ = project_deficit(result.x[count:],total,cap)
    sizes[sized] = np.sqrt(1.-area)
    _,_,_,violation = native.evaluate(current.ravel(),sizes,box)
    return current,area,int(result.nfev),float(violation)


def controls():
    z = np.array([-.20,.15,.25,.37,.45])
    projected,free = project_deficit(z,.72,.24)
    np.testing.assert_allclose(projected.sum(),.72,atol=2e-15,rtol=0.)
    target = np.arange(len(z))*.13
    measurements = [((project_deficit(z+d,.72,.24)[0]-project_deficit(z-d,.72,.24)[0])@target)/2e-6
                    for d in np.eye(len(z))*1e-6]
    expected = np.where(free,target-target[free].mean(),0.)
    np.testing.assert_allclose(measurements,expected,atol=2e-10,rtol=0.)


def reseat(pose,tiles,index):
    angle = (.135,-.211,.301,-.36)[(index-1)%4]
    c,s = np.cos(angle),np.sin(angle)
    rotation = np.array([[c,-s],[s,c]])
    proposal = pose.copy()
    origin = pose[tiles,:2].mean(axis=0)
    proposal[tiles,:2] = (pose[tiles,:2]-origin)@rotation.T+origin
    proposal[tiles,2] += angle
    return proposal,angle


def grow(job):
    n,index,source,pose,record,goal,variant,margin,iterations,release,kick,extra = job
    clock = perf_counter()
    native = SizePressure(ROOT/'size_pressure.dll')
    subset = record['helper_sizes']
    sized = np.array([*[i for i,_ in subset],n-1])
    side = np.array([*[width for _,width in subset],record['size']])
    deficit = np.maximum(0.,1.-side**2)
    starting = float(deficit.sum())
    rotation = 0.
    if kick:
        pose,rotation = reseat(pose,sized,kick)
        deficit += extra/len(sized)
    distance = cKDTree(pose[sized,:2]).query(pose[:,:2])[0]
    area = deficit.copy()
    trace = []
    for progress,halo in ((0.,1.15),(.14,1.42),(.28,1.83),(.45,2.38),(.60,3.05),(.75,4.2),(.88,6.),(1.,np.inf)):
        box = goal+margin*np.sin(np.pi*progress)**2
        movable = distance<=(np.inf if progress>=release else halo)
        pose,area,evaluations,violation = stage(native,pose,sized,deficit,area,movable,box,
                                                 1.-progress,iterations if progress<1. else 3*iterations,variant=='allocate')
        trace.append(dict(progress=progress,box=float(box),remaining_area_deficit=float(area.sum()),evaluations=evaluations,
                          largest_local_deficit=float(area.max()),violation=violation))
    pose,(violation,loss) = assess(native,pose,goal)
    length,safe = float_side(pose)
    summary = dict(n=n,index=index,source=source,group=len(sized),source_deficit=starting,
                   starting_deficit=float(deficit.sum()),rotation=rotation,
                   mode=variant,margin=margin,release=release,violation=violation,loss=loss,trace=trace,
                   estimated_side=length if np.isfinite(length) else None,seconds=perf_counter()-clock)
    return summary,pose,safe


def checkpoints(paths,specs):
    candidates = {n:[] for n in specs}
    for path in paths:
        with (path/'trials.jsonl').open(encoding='utf-8') as journal:
            details = {r['index']:r for r in map(json.loads,journal)}
        with np.load(path/'partial_witnesses.npz') as layouts:
            for key in layouts.files:
                _,amount,slot = key.split('_')
                n = int(amount)
                if n in candidates:
                    candidates[n].append((details[int(slot)],layouts[key],path.name))
    return candidates


def run(args):
    controls()
    specs = {int(row['n']):row for row in targets() if int(row['n']) in args.sizes}
    best = {n:Decimal(row['incumbent_side']) for n,row in specs.items()}
    native = (ROOT/'grow_energy.dll').resolve()
    jobs = []
    for n,choices in checkpoints(args.checkpoints,specs).items():
        box = float(specs[n]['published_side'])-6e-7
        ordered = sorted(choices,key=lambda record:(record[0]['area_deficit'],record[2],record[0]['index']))
        for r,pose,source in ordered[:args.seeds]:
            for mode in args.modes:
                for margin in args.margins:
                    for kick in range(args.kicks+1):
                        jobs.append((n,len(jobs),f"{source}_{r['index']}",pose,r,box,mode,margin,args.iterations,
                                     args.release,kick,args.extra_deficit))
    if not jobs:
        raise ValueError('Provide a checked group-size starting layout')
    args.output.mkdir(parents=True,exist_ok=False)
    cases,verified = [],[]
    wins = {}
    with ProcessPoolExecutor(max_workers=args.workers) as pool, \
            (args.output/'trials.jsonl').open('x',encoding='utf-8') as journal:
        working = [pool.submit(grow,job) for job in jobs]
        for k,future in enumerate(as_completed(working),1):
            row,pose,safe = future.result()
            journal.write(json.dumps(row)+'\n')
            journal.flush()
            cases.append((row,pose,safe))
            if k%8==0 or k==len(jobs):
                print(f'Screened {k}/{len(jobs)} area restoration paths',flush=True)
        follow = {}
        for n in specs:
            goal = float(specs[n]['published_side'])-6e-7
            for mode in args.modes:
                selected = [r for r in cases if r[0]['n']==n and r[0]['mode']==mode]
                selected.sort(key=lambda r:(r[0]['violation'],r[0]['loss'],r[0]['index']))
                for row,pose,safe in selected[:args.finalists]:
                    future = pool.submit(refine,native,(n,row['source'],row['index']),pose,goal,float(best[n]))
                    follow[future] = row,safe
        for future in as_completed(follow):
            row,earlier = follow[future]
            details,refitted,_ = future.result()
            n,index = row['n'],row['index']
            for phase,placement in (('screen',earlier),('refit',refitted)):
                coords = list(decimal_rows(placement)) if placement is not None else None
                checks = evaluate_transports(n,coords) if coords is not None else None
                verified.append(dict(n=n,index=index,source=row['source'],mode=row['mode'],phase=phase,
                                     checks=checks,violation=details[3],additional_lps=details[-1]))
                if checks and all(c['side'] for c in checks.values()):
                    side = max(Decimal(c['side']) for c in checks.values())
                    save_candidates(args.output/f'closest_{n}_{index}_{phase}.csv',{n:coords})
                    if side<best[n]:
                        best[n] = side
                        wins[n] = coords
                        save_candidates(args.output/'verified_improvements.csv',wins)
                        print(f'n={n}: v20 accepted {side}',flush=True)
    summary = dict(paths=len(jobs),refits=len(follow),checked=verified,best={n:str(side) for n,side in best.items()})
    (args.output/'result.json').write_text(json.dumps(summary,indent=2)+'\n',encoding='utf-8')


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output',type=Path)
    parser.add_argument('--checkpoints',type=Path,nargs='+',required=True)
    parser.add_argument('--sizes',nargs='+',choices=(456,738,794),default=[456,738,794],type=int)
    parser.add_argument('--seeds',type=int,default=3)
    parser.add_argument('--iterations',type=int,default=135)
    parser.add_argument('--margins',nargs='+',type=float,default=[0.,.031])
    parser.add_argument('--release',type=float,default=1.,help='Growth fraction at which the whole packing may move')
    parser.add_argument('--modes',nargs='+',choices=('fixed','allocate'),default=['fixed','allocate'])
    parser.add_argument('--kicks',type=int,default=0,help='Number of additional rotated patch starts for each seed')
    parser.add_argument('--extra-deficit',type=float,default=.11,help='Extra temporary area slack in rotated patch starts')
    parser.add_argument('--finalists',type=int,default=2)
    parser.add_argument('--workers',type=int,default=4)
    args = parser.parse_args()
    if (min(args.seeds,args.iterations,args.finalists,args.workers)<1 or min(*args.margins,args.kicks,args.extra_deficit)<0. or
            args.extra_deficit>.2 or not 0.<=args.release<=1.):
        parser.error('Use positive search budgets and nonnegative margins')
    run(args)
