"""Search packing basins by optimizing temporary square sizes at fixed total area."""

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import csv
import ctypes
from decimal import Decimal
import json
from pathlib import Path
from time import perf_counter

import numpy as np
from scipy.optimize import minimize

from autoresearch.common.geometry import groups, save_candidates
from autoresearch.common.polish import CLEARANCE, decimal_rows, pair_geometry, spans, try_step
from autoresearch.temp2.search_gpu import Pressure, recenter
from autoresearch.temp4.tighten_roundtrip import evaluate_transports
from autoresearch.temp5.refit import assess, float_side, refine
from autoresearch.temp5.setup import ROOT, targets


class SizePressure(Pressure):
    def __init__(self,path):
        super().__init__(path)
        self.size_pressure = self.library.packing_size_energy
        self.size_pressure.argtypes = [self.pointer,self.pointer,ctypes.c_int,ctypes.c_double,ctypes.c_double,
                                       self.pointer,self.pointer,self.pointer]
        self.size_pressure.restype = ctypes.c_double

    def evaluate(self,pose,sizes,box):
        gradient = np.empty_like(pose)
        size_gradient = np.empty_like(sizes)
        maximum = ctypes.c_double()
        value = self.size_pressure(pose.ctypes.data_as(self.pointer),sizes.ctypes.data_as(self.pointer),len(sizes),
                                   box,CLEARANCE,gradient.ctypes.data_as(self.pointer),
                                   size_gradient.ctypes.data_as(self.pointer),ctypes.byref(maximum))
        return value,gradient,size_gradient,maximum.value


def scaled(log_sides,conserve):
    sizes = np.exp(log_sides)
    if conserve:
        sizes /= np.sqrt(np.mean(sizes**2))
    return sizes


def log_gradient(sizes,derivative,conserve):
    answer = sizes*derivative
    if conserve:
        answer -= sizes**2*answer.mean()
    return answer


def controls(library):
    native = SizePressure(library)
    pose = np.array([.50,.59,.19,1.31,.93,-.33,2.13,1.54,.08,1.38,1.77,.35,.68,1.99,-.14])
    units = np.ones(5)
    soft,g,_,worst = native.evaluate(pose,units,2.62)
    base = native.objective(pose,5,2.62)
    np.testing.assert_allclose([soft,worst],[base[0],base[2]],rtol=0.,atol=2e-14)
    np.testing.assert_allclose(g,base[1],rtol=0.,atol=2e-14)
    rng = np.random.default_rng(11660)
    samples = 0
    for conserve in (True,False):
        for _ in range(10):
            state = np.r_[pose+rng.normal(0.,.042,len(pose)),rng.uniform(-.17,.17,5)]

            def cost(z):
                sizes = scaled(z[-5:],conserve)
                if conserve:
                    np.testing.assert_allclose(sizes@sizes,5.,rtol=0.,atol=3e-15)
                value,position,side,_ = native.evaluate(z[:-5],sizes,2.62)
                return value,np.r_[position,log_gradient(sizes,side,conserve)]

            probes = np.eye(len(state))*2e-7
            measured = [(cost(state+step)[0]-cost(state-step)[0])/4e-7 for step in probes]
            np.testing.assert_allclose(cost(state)[1],measured,rtol=0.,atol=5e-8)
            samples += len(state)
    return samples


def signature(pose,threshold=.007):
    i,j,*_,dot,_,support = pair_geometry(pose,1.44)
    close = np.max(abs(dot),axis=1)-support<threshold
    return set(zip(i[close],j[close]))


def size_field(native,pose,target,index,rng):
    xy = pose[:,:2]
    direction = np.array([np.cos(index*.77),np.sin(index*.77)])
    if index%3==0:
        _,_,load,_ = native.evaluate(recenter(pose,target).ravel(),np.ones(len(pose)),target)
        # Smooth the pressure around the most congested tiles to move a whole contact neighborhood.
        dist = ((xy[:,None,:]-xy[None,:,:])**2).sum(axis=2)
        demand = -(np.exp(-dist/3.2)@load)
        demand += .18*max(.0001,float(np.max(abs(demand))))*np.sin((xy@direction)*1.3+rng.uniform(-np.pi,np.pi))
    elif index%3==1:
        demand = np.sin((xy@direction)*(.85+.16*(index%5))+rng.uniform(-np.pi,np.pi))
        demand += .32*np.cos((xy@direction[::-1])*1.9+rng.uniform(-np.pi,np.pi))
    else:
        tilt = np.abs(pose[:,2])>.085
        demand = np.where(tilt,-.7,.28)+.62*np.cos((xy@direction)*(1.08+.21*(index%4)))
    demand -= demand.mean()
    return demand/max(float(np.max(abs(demand))),1e-8)


def settle(native,pose,logs,box,cap,preferred,weight,conserve,iterations):
    n = len(pose)
    start = np.r_[pose.ravel(),np.clip(logs,-cap,cap)]
    limits = [(None,None)]*(3*n)+[(-cap,cap)]*n

    def penalty(state):
        w = state[3*n:]
        size = scaled(w,conserve)
        val,g,gs,_ = native.evaluate(state[:3*n],size,box)
        distance = w-preferred
        return val+.5*weight*(distance@distance),np.r_[g,log_gradient(size,gs,conserve)+weight*distance]

    solved = minimize(penalty,start,jac=True,method='L-BFGS-B',bounds=limits,
                      options={'maxiter':iterations,'gtol':7e-10,'ftol':3e-14,'maxls':32})
    return solved.x[:3*n].reshape(n,3),solved.x[3*n:],int(solved.nfev)


def sweep(job):
    n,label,index,variant,base,goal,before,library,iterations,late = job
    native = SizePressure(library)
    began = perf_counter()
    rng = np.random.default_rng(850183+n*17+index*913)
    width = max(before,float(max(spans(base))))
    desired = size_field(native,base,goal,index,rng)
    conserve = variant=='balanced'
    strength = 0. if variant=='unit' else (.052,.088,.135)[(index//3)%3]
    orientation = rng.standard_normal(base.shape)
    start_box = width+(.031 if late else .009)
    final_box = width+.003 if late else goal
    pose = recenter(base,start_box)
    pose += orientation*np.array([.021,.021,.029])
    logs = strength*.45*desired
    trace = []
    for fraction,preference,progress in ((1.,.75,0.),(.85,.45,.16),(.60,.23,.33),(.37,.10,.53),
                                         (.18,0.,.69),(.062,0.,.83),(.015,0.,.93)):
        box = final_box+(start_box-final_box)*(1.-progress)**1.6
        cap = strength*fraction
        if cap:
            weight = .006 + (.018 if fraction<.1 else 0.)
            pose,logs,calls = settle(native,pose,logs,box,cap,cap*preference*desired,
                                     weight,conserve,iterations)
        else:
            pose = native.repair(pose,box,iterations)
            calls = 0
        sizes = scaled(logs,conserve)
        energy,_,_,residual = native.evaluate(pose.ravel(),sizes,box)
        trace.append(dict(box=box,cap=cap,energy=energy,worst=residual,evaluations=calls,
                          area=float(sizes@sizes),min_side=float(sizes.min()),max_side=float(sizes.max())))
    pose = native.repair(pose,final_box,3*iterations)
    estimate,safe = float_side(pose)
    if late and safe is not None:
        for trust in (0.,.016,.005):
            safe = try_step(safe,trust,release_upright=True,method='highs-ipm')
        estimate = float(max(spans(safe)))
        pose = safe
    pose, (worst, loss) = assess(native,pose,goal)
    delta = signature(base)^signature(pose)
    metadata = dict(n=n,source=label,index=index,family=variant,spread=strength,contact_changes=len(delta),
                    target_violation=worst,loss=loss,estimated_side=estimate,seconds=perf_counter()-began,
                    trace=trace)
    return metadata,pose,safe


def references(n,incumbent):
    yield 'incumbent',incumbent[n]
    if n==794:
        path = ROOT/'weld_verification'/'closest_794.csv'
        yield 'weld',dict(groups(path))[n]
    else:
        path = ROOT/'public_refresh'/'shubin_alternate_seeds.csv'
        yield 'gallery',dict(groups(path))[n]


def run(args):
    library = args.library.resolve()
    count = controls(library)
    specs = {int(row['n']):row for row in targets()}
    incumbent = dict(groups(ROOT/'incumbent.csv'))
    best = {n:Decimal(specs[n]['incumbent_side']) for n in args.sizes}
    goal = {n:float(specs[n]['published_side'])-3e-7 for n in args.sizes}
    jobs = [(n,label,index,family,np.asarray(coords,float),goal[n],float(best[n]),library,args.iterations,args.late)
            for n in args.sizes for label,coords in references(n,incumbent)
            for index in range(args.seeds) for family in args.families]
    args.output.mkdir(parents=True,exist_ok=False)
    by_n = {n:[] for n in args.sizes}
    accepted = {}
    checks = []

    def save(n,index,source,pose):
        coords = list(decimal_rows(pose))
        outcome = evaluate_transports(n,coords)
        values = [item['side'] for item in outcome.values()]
        checks.append(dict(n=n,index=index,source=source,checks=outcome))
        if all(values):
            size = max(map(Decimal,values))
            save_candidates(args.output/f'closest_{n}_{source}_{index}.csv',{n:coords})
            if size<best[n]:
                best[n]=size
                accepted[n]=coords
                save_candidates(args.output/'verified_improvements.csv',accepted)
                print(f'n={n}: v20 accepted {size}',flush=True)

    with ProcessPoolExecutor(max_workers=args.workers) as pool, \
            (args.output/'trials.jsonl').open('x',encoding='utf-8') as file:
        work = [pool.submit(sweep,job) for job in jobs]
        for i,future in enumerate(as_completed(work),1):
            row,pose,safe = future.result()
            if not np.isfinite(row['estimated_side']):
                row['estimated_side'] = None
            file.write(json.dumps(row)+'\n')
            file.flush()
            by_n[row['n']].append((row,pose,safe))
            if i%12==0 or i==len(work):
                print(f'Completed {i}/{len(work)} size schedules',flush=True)
        work = {}
        def rank(candidate):
            meta,_,_ = candidate
            side = meta['estimated_side']
            return (side if side is not None else float('inf'),meta['target_violation'],meta['loss'])

        for n,batch in by_n.items():
            for f,family in enumerate(args.families):
                selected = sorted((x for x in batch if x[0]['family']==family),key=rank)[:args.finalists]
                for j,(row,pose,safe) in enumerate(selected):
                    index = f*args.finalists+j
                    if safe is not None:
                        save(n,index,'closed',safe)
                    tag = n,row['source'],index
                    future = pool.submit(refine,library,tag,pose,goal[n],float(best[n]))
                    work[future] = n,index
        for i,future in enumerate(as_completed(work),1):
            n,index = work[future]
            row,pose,_ = future.result()
            if pose is not None:
                save(n,index,'refit',pose)
            else:
                checks.append(dict(n=n,index=index,source='refit',checks=None,worst=row[3]))
            if i%6==0 or i==len(work):
                print(f'Completed {i}/{len(work)} constant-size refits',flush=True)
    (args.output/'result.json').write_text(json.dumps(dict(controls=count,starts=len(jobs),refits=len(work),
        best={n:str(v) for n,v in best.items()},checks=checks),indent=2)+'\n',encoding='utf-8')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output',type=Path)
    parser.add_argument('--library',type=Path,default=ROOT/'size_pressure.dll')
    parser.add_argument('--sizes',nargs='+',type=int,default=[456,738,794])
    parser.add_argument('--seeds',type=int,default=4)
    parser.add_argument('--families',nargs='+',choices=['balanced','unconstrained','unit'],
                        default=['balanced','unconstrained','unit'])
    parser.add_argument('--iterations',type=int,default=125)
    parser.add_argument('--workers',type=int,default=3)
    parser.add_argument('--finalists',type=int,default=1)
    parser.add_argument('--late',action='store_true',help='restore unit sides in a wider box before LP compaction')
    args = parser.parse_args()
    if min(args.seeds,args.iterations,args.workers,args.finalists)<1:
        parser.error('Use positive search budgets')
    run(args)
