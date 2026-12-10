"""Insert a square while sharing the available area among the other squares."""

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from decimal import Decimal
import json
from pathlib import Path
from time import perf_counter

import numpy as np
from scipy.optimize import minimize

from autoresearch.common.geometry import groups, save_candidates
from autoresearch.common.polish import decimal_rows
from autoresearch.temp2.search_gpu import recenter
from autoresearch.temp4.tighten_roundtrip import evaluate_transports
from autoresearch.temp5.balanced_sizes import SizePressure, scaled
from autoresearch.temp5.grow_insertions import cavities
from autoresearch.temp5.refit import assess, float_side, refine
from autoresearch.temp5.setup import ROOT, targets


def sizes_at(logs,entering,balanced):
    sizes = scaled(logs,balanced)
    if balanced:
        sizes *= np.sqrt((len(logs)+1-entering**2)/len(logs))
    return np.r_[sizes,entering]


def objective(native,z,entering,box,preferred,weight,balanced):
    count = len(preferred)
    w = z[-count:]
    sizes = sizes_at(w,entering,balanced)
    cost,shape,derivative,_ = native.evaluate(z[:-count],sizes,box)
    old = sizes[:-1]
    grad = old*derivative[:-1]
    if balanced:
        grad -= old**2*grad.sum()/(old@old)
    drift = w-preferred
    return cost+.5*weight*(drift@drift),np.r_[shape,grad+weight*drift]


def control(library):
    native = SizePressure(library)
    seed = np.array([.50,.59,.19,1.31,.93,-.33,2.13,1.54,.08,1.38,1.77,.35,.68,1.99,-.14])
    rng = np.random.default_rng(11660)
    count = 0
    for r in (.55,.78,.96):
        for conserve in (True,False):
            state = np.r_[seed+rng.normal(0.,.04,len(seed)),rng.uniform(-.135,.135,4)]
            if conserve:
                sizes = sizes_at(state[-4:],r,True)
                np.testing.assert_allclose(sizes@sizes,5.,rtol=0.,atol=3e-15)

            def cost(z):
                return objective(native,z,r,2.62,np.full(4,.01),.02,conserve)

            measured = [(cost(state+step)[0]-cost(state-step)[0])/4e-7 for step in np.eye(len(state))*2e-7]
            np.testing.assert_allclose(cost(state)[1],measured,rtol=0.,atol=5e-8)
            count += len(state)
    return count


def grow(job):
    n,source,index,mode,cap,placement,frame,goal,library,iterations = job
    native = SizePressure(library)
    clock = perf_counter()
    base = np.vstack((frame,placement))
    start = min(.83,max(.25,cap-.015))
    distance = np.sum((frame[:,:2]-placement[:2])**2,axis=1)
    field = -.82*np.exp(-distance/6.)
    pose = base.copy()
    logs = np.zeros(n-1)
    balanced = mode=='balanced'
    trace = []
    for progress in (.0,.14,.29,.45,.60,.74,.87,.96):
        box = goal + .034*(1.-progress)**1.5
        entering = start+(1.-start)*(progress**.87)
        allowance = .117*(1.-progress)**.76 if mode!='unit' else 0.
        desired = allowance*field
        state = np.r_[pose.ravel(),np.clip(logs,-allowance,allowance)]
        bounds = [(None,None)]*(3*n)+[(-allowance,allowance)]*(n-1)

        def loss(z):
            return objective(native,z,entering,box,desired,.012,balanced)

        result = minimize(loss,state,method='L-BFGS-B',jac=True,bounds=bounds,
                          options={'maxiter':iterations,'gtol':7e-10,'ftol':3e-14,'maxls':32})
        pose = result.x[:3*n].reshape(n,3)
        logs = result.x[3*n:]
        sizes = sizes_at(logs,entering,balanced)
        _,_,_,gap = native.evaluate(pose.ravel(),sizes,box)
        trace.append(dict(area=float(sizes@sizes),box=box,entering=entering,violation=gap,
                          evaluations=int(result.nfev)))
    pose = native.repair(pose,goal,3*iterations)
    pose,(violation,energy) = assess(native,pose,goal)
    estimate,safe = float_side(pose)
    row = dict(n=n,source=source,index=index,mode=mode,capacity=cap,trace=trace,seconds=perf_counter()-clock,
               violation=violation,energy=energy,estimated_side=estimate if np.isfinite(estimate) else None)
    return row,pose,safe


def run(args):
    library = args.library.resolve()
    controls = control(library)
    specs = {int(row['n']):row for row in targets()}
    prior = dict(groups(ROOT/'predecessors.csv'))
    paths = {456:ROOT/'weld_verification'/'partial_456.csv',738:ROOT/'corners_633_donor'/'partial_738.csv',
             794:ROOT/'weld_search'/'repair_partial_794'/'partial_794.csv'}
    best = {n:Decimal(specs[n]['incumbent_side']) for n in args.sizes}
    boxes = {n:float(specs[n]['published_side'])-3e-7 for n in args.sizes}
    jobs = []
    for n in args.sizes:
        target=boxes[n]
        alt_n,alt=next(groups(paths[n]))
        if alt_n!=n-1:
            raise ValueError(f'n={n}: insertion donor must contain n-1 squares')
        for source,tiles in (('predecessor',prior[n-1]),('alternate',alt)):
            frame = recenter(np.asarray(tiles,float),target+.034)
            for index,(length,pose) in enumerate(cavities(frame,target+.034,args.sites,spacing=.57)):
                for mode in ('balanced','unconstrained','unit'):
                    jobs.append((n,source,index,mode,length,pose,frame,target,library,args.iterations))
    args.output.mkdir(parents=True,exist_ok=False)
    by_n = {n:[] for n in args.sizes}
    checks = []
    accepted = {}

    def save(n,index,pose):
        rows = list(decimal_rows(pose))
        scored = evaluate_transports(n,rows)
        values = [item['side'] for item in scored.values()]
        checks.append(dict(n=n,index=index,checks=scored))
        if all(values):
            side = max(map(Decimal,values))
            save_candidates(args.output/f'closest_{n}_{index}.csv',{n:rows})
            if side<best[n]:
                best[n]=side
                accepted[n]=rows
                save_candidates(args.output/'verified_improvements.csv',accepted)
                print(f'n={n}: v20 accepted {side}',flush=True)

    with ProcessPoolExecutor(max_workers=args.workers) as pool, \
            (args.output/'trials.jsonl').open('x',encoding='utf-8') as file:
        work = [pool.submit(grow,job) for job in jobs]
        for i,future in enumerate(as_completed(work),1):
            meta,pose,safe = future.result()
            file.write(json.dumps(meta)+'\n')
            file.flush()
            by_n[meta['n']].append((meta,pose,safe))
            if i%12==0 or i==len(work):
                print(f'Completed {i}/{len(work)} area-transfer insertions',flush=True)
        work = {}
        def rank(res):
            info = res[0]
            side = info['estimated_side']
            return (float('inf') if side is None else side,info['violation'],info['energy'])

        for n,batch in by_n.items():
            for i,mode in enumerate(('balanced','unconstrained','unit')):
                options = [item for item in batch if item[0]['mode']==mode]
                if not options:
                    continue
                meta,pose,safe = min(options,key=rank)
                if safe is not None:
                    save(n,i,safe)
                work[pool.submit(refine,library,(n,meta['source'],i),pose,boxes[n],float(best[n]))]=(n,i+3)
        for future in as_completed(work):
            n,index = work[future]
            data,pose,_ = future.result()
            if pose is not None:
                save(n,index,pose)
            else:
                checks.append(dict(n=n,index=index,checks=None,violation=data[3]))
    (args.output/'result.json').write_text(json.dumps(dict(controls=controls,starts=len(jobs),refits=len(work),
        best={n:str(v) for n,v in best.items()},checks=checks),indent=2)+'\n',encoding='utf-8')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output',type=Path)
    parser.add_argument('--library',type=Path,default=ROOT/'size_pressure.dll')
    parser.add_argument('--sizes',nargs='+',choices=(456,738,794),type=int,default=[456,738,794])
    parser.add_argument('--sites',type=int,default=5)
    parser.add_argument('--workers',type=int,default=3)
    parser.add_argument('--iterations',type=int,default=135)
    args = parser.parse_args()
    if min(args.sites,args.workers,args.iterations)<1:
        parser.error('Use positive search budgets')
    run(args)
