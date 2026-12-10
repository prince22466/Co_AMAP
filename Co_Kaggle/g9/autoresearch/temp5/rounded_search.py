"""Temporarily round unit-square corners during insertion and compression."""

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import ctypes
from decimal import Decimal
import json
from pathlib import Path
from time import perf_counter

import numpy as np
from scipy.optimize import minimize
from scipy.spatial import ConvexHull

from autoresearch.common.geometry import groups, save_candidates
from autoresearch.common.polish import CLEARANCE, decimal_rows, spans
from autoresearch.temp2.search_gpu import Pressure, recenter
from autoresearch.temp4.tighten_roundtrip import evaluate_transports
from autoresearch.temp5.balanced_sizes import references, signature
from autoresearch.temp5.graft_augment_seeds import ALTERNATES
from autoresearch.temp5.grow_insertions import cavities
from autoresearch.temp5.refit import assess, float_side, refine
from autoresearch.temp5.setup import ROOT, targets


class RoundedPressure(Pressure):
    def __init__(self, path):
        super().__init__(path)
        self.rounded = self.library.rounded_energy
        self.rounded.argtypes = [self.pointer,ctypes.c_int,self.pointer,self.pointer,
                                 ctypes.c_double,ctypes.c_double,self.pointer,self.pointer]
        self.rounded.restype = ctypes.c_double

    def evaluate(self, pose, width, diameter, box):
        gradient = np.empty_like(pose)
        maximum = ctypes.c_double()
        def pointer(array):
            return array.ctypes.data_as(self.pointer)
        value = self.rounded(pointer(pose),len(width),pointer(width),pointer(diameter),box,
                             CLEARANCE,pointer(gradient),ctypes.byref(maximum))
        return value,gradient,maximum.value

    def settle(self, pose, width, diameter, box, iterations):
        def loss(state):
            return self.evaluate(state,width,diameter,box)[:2]
        result = minimize(loss,pose.ravel(),jac=True,method='L-BFGS-B',
                          options={'maxiter':iterations,'gtol':9e-11,'ftol':3e-15,'maxls':32})
        return result.x.reshape(-1,3),int(result.nfev)


def expected_penetration(pose, width, diameter):
    corners = np.array([[-1,-1],[-1,1],[1,-1],[1,1]])
    c,s = np.cos(pose[:,2]),np.sin(pose[:,2])
    basis = np.stack((np.column_stack((c,s)),np.column_stack((-s,c))),axis=1)
    parts = (corners@basis)*(width-diameter)[:,None,None]/2
    hull = ConvexHull((parts[0,:,None]+parts[1,None,:]).reshape(-1,2))
    delta = pose[1,:2]-pose[0,:2]
    distance = np.max(hull.equations[:,:2]@delta+hull.equations[:,2])
    if distance>0.:
        start = hull.points[hull.simplices[:,0]]
        line = hull.points[hull.simplices[:,1]]-start
        offset = delta-start
        coordinate = np.clip(np.sum(offset*line,axis=1)/np.sum(line*line,axis=1),0.,1.)
        distance = np.min(np.linalg.norm(offset-coordinate[:,None]*line,axis=1))
    return max(0.,diameter.sum()/2+CLEARANCE-distance)


def controls(library):
    native = RoundedPressure(library)
    rng = np.random.default_rng(116664)
    pose = np.array([.50,.59,.19,1.31,.93,-.33,2.13,1.54,.08,1.38,1.77,.35,.68,1.99,-.14])
    normal = native.objective(pose,5,2.62)
    ordinary = native.evaluate(pose,np.ones(5),np.zeros(5),2.62)
    for base,new in zip(normal,ordinary,strict=True):
        np.testing.assert_array_equal(base,new)
    for trial in range(160):
        start = np.array([[3.,3.,0.],[3.75,3.8,0.]])
        if trial:
            start[1,:2] = start[0,:2]+rng.uniform(-1.25,1.25,2)
            start[:,2] = 0. if trial%4==0 else rng.uniform(-.7,.7,2)
        width = rng.uniform(.72,1.,2)
        diameter = rng.uniform(.12,.81,2)*width
        observed = native.evaluate(start.ravel(),width,diameter,7.)[2]
        np.testing.assert_allclose(observed,expected_penetration(start,width,diameter),rtol=0.,atol=2e-14)
    for _ in range(20):
        test = pose+rng.normal(0.,.045,len(pose))
        width = rng.uniform(.82,1.,5)
        diameter = rng.uniform(.20,.70,5)
        analytic = native.evaluate(test,width,diameter,2.4)[1]
        offsets = np.eye(len(test))*2e-7
        numeric = [(native.evaluate(test+d,width,diameter,2.4)[0]-
                    native.evaluate(test-d,width,diameter,2.4)[0])/4e-7 for d in offsets]
        np.testing.assert_allclose(analytic,numeric,rtol=0.,atol=4e-8)
    return dict(pairs=160,derivatives=300,unit_kernel_equal=True)


def shape(width, rounded_fraction, variant):
    diameter = width*rounded_fraction
    if variant=='round':
        return width,diameter
    if variant=='equal_area':
        width = np.sqrt(width**2-(1-np.pi/4)*diameter**2)
    return width,np.zeros_like(width)


def sweep(job):
    n,label,index,variant,base,site,target,incumbent,library,iterations,late = job
    native = RoundedPressure(library)
    before = perf_counter()
    rng = np.random.default_rng(78451+171*n+4139*index)
    margin = (.018,.054,.096)[index%3]
    start_box = max(incumbent,float(max(spans(base))))+margin
    final_box = incumbent+.004 if late else target
    field = np.ones(n)
    if site is None:
        pose = recenter(base,start_box)
        if index%2:
            distance = np.linalg.norm(pose[:,:2]-pose[index*89%n,:2],axis=1)
            field = .20+.80*np.exp(-(distance/3.5)**2)
    else:
        capacity,seat = site
        anchored = recenter(base,target)
        opened = recenter(anchored,start_box)
        pose = np.vstack((opened,np.r_[seat[:2]+opened[0,:2]-anchored[0,:2],seat[2]]))
        if index%2:
            distance = np.linalg.norm(pose[:,:2]-pose[-1,:2],axis=1)
            field = .30+.70*np.exp(-(distance/3.)**2)
    jitter = (.012,.026,.057)[index%3]
    pose += rng.normal(0.,jitter,pose.shape)*np.array([.8,.8,1.3])
    maximum_round = (.38,.59,.77)[index%3]
    trace = []
    for step,progress in enumerate((0.,.14,.28,.43,.57,.70,.81,.90,.96,1.)):
        box = final_box+(start_box-final_box)*(1.-progress)**1.4
        width = np.ones(n)
        if site is not None:
            width[-1] = 1.-(1.-np.clip(capacity,.46,.88))*(1-progress)**1.06
        fraction = maximum_round*field*(1-progress)**1.22
        width,diameter = shape(width,fraction,variant)
        pose,calls = native.settle(pose,width,diameter,box,iterations if step<8 else 2*iterations)
        energy,_,violation = native.evaluate(pose.ravel(),width,diameter,box)
        trace.append(dict(box=box,worst=violation,energy=energy,evaluations=calls,
                          diameter=float(max(diameter)),area=float(width@width-(1-np.pi/4)*(diameter@diameter))))
    estimated,safe = float_side(pose)
    pose,(violation,energy) = assess(native,pose,target)
    compare = pose if site is None else pose[:-1]
    changed = len(signature(base)^signature(compare))
    row = dict(n=n,source=label,index=index,family=variant,site=None if site is None else site[0],
               estimated_side=estimated if np.isfinite(estimated) else None,worst=violation,loss=energy,
               near_contacts_changed=changed,trace=trace,seconds=perf_counter()-before)
    return row,pose,safe


def run(args):
    library = args.library.resolve()
    tests = controls(library)
    specs = {int(row['n']):row for row in targets() if int(row['n']) in args.sizes}
    incumbent = dict(groups(ROOT/'incumbent.csv'))
    previous = dict(groups(ROOT/'predecessors.csv'))
    goal = {n:float(row['published_side'])-3e-7 for n,row in specs.items()}
    best = {n:Decimal(row['incumbent_side']) for n,row in specs.items()}
    jobs = []
    for n in specs:
        if 'full' in args.sources:
            for label,coords in references(n,incumbent):
                base = np.asarray(coords,dtype=float)
                jobs.extend((n,label,i,family,base,None,goal[n],float(best[n]),library,args.iterations,args.late)
                            for i in range(args.seeds) for family in args.families)
        if 'partial' in args.sources:
            partial = dict(groups(ALTERNATES[n]))[n-1]
            for label,coords in (('predecessor',previous[n-1]),('alternate',partial)):
                base = np.asarray(coords,dtype=float)
                locations = list(cavities(recenter(base,goal[n]),goal[n],args.seeds,spacing=.63))
                jobs.extend((n,label,i,family,base,location,goal[n],float(best[n]),library,args.iterations,args.late)
                            for i,location in enumerate(locations) for family in args.families)
    args.output.mkdir(parents=True,exist_ok=False)
    screened = []
    checked = []
    winners = {}

    def verify(row,pose,stage):
        n = row['n']
        path = args.output/f"closest_{n}_{row['source']}_{row['index']}_{row['family']}_{stage}.csv"
        checks = None
        if pose is not None:
            coords = list(decimal_rows(pose))
            checks = evaluate_transports(n,coords)
            values = [column['side'] for column in checks.values()]
            if all(values):
                side = max(map(Decimal,values))
                save_candidates(path,{n:coords})
                if side<best[n]:
                    best[n] = side
                    winners[n] = coords
                    save_candidates(args.output/'verified_improvements.csv',winners)
                    print(f'n={n}: v20 accepted {side}',flush=True)
        checked.append(dict(n=n,source=row['source'],index=row['index'],family=row['family'],
                            stage=stage,checks=checks,path=path.name if path.exists() else None))

    with ProcessPoolExecutor(max_workers=args.workers) as pool, \
            (args.output/'trials.jsonl').open('x',encoding='utf-8') as file:
        pending = [pool.submit(sweep,job) for job in jobs]
        for done,future in enumerate(as_completed(pending),1):
            row,pose,safe = future.result()
            file.write(json.dumps(row)+'\n')
            file.flush()
            screened.append((row,pose,safe))
            if done%12==0 or done==len(jobs):
                print(f'Completed {done}/{len(jobs)} rounded search paths',flush=True)
        refits = {}
        for n in specs:
            for family in args.families:
                options = [item for item in screened if item[0]['n']==n and item[0]['family']==family]
                if not options:
                    continue
                closest = sorted((item for item in options if item[2] is not None),
                                 key=lambda item:item[0]['estimated_side'])
                for row,_,safe in closest[:args.finalists]:
                    verify(row,safe,'screen')
                most_feasible = sorted(options,key=lambda item:(item[0]['worst'],item[0]['loss']))
                choices = [*closest[:1],*most_feasible]
                visited = set()
                for row,pose,_ in choices:
                    recipe = row['source'],row['index']
                    if recipe in visited:
                        continue
                    visited.add(recipe)
                    future = pool.submit(refine,library,(n,row['source'],row['index']),pose,goal[n],float(best[n]))
                    refits[future] = row
                    if len(visited)==args.finalists:
                        break
        for future in as_completed(refits):
            _,pose,_ = future.result()
            verify(refits[future],pose,'refit')
    summary = dict(controls=tests,paths=len(jobs),refits=len(refits),checked=checked,
                   best={n:str(side) for n,side in best.items()})
    (args.output/'result.json').write_text(json.dumps(summary,indent=2)+'\n',encoding='utf-8')


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output',type=Path)
    parser.add_argument('--library',type=Path,default=ROOT/'rounded_pressure.dll')
    parser.add_argument('--sizes',nargs='+',choices=(456,738,794),default=[456,738,794],type=int)
    parser.add_argument('--families',nargs='+',choices=('round','equal_area','unit'),default=['round','equal_area','unit'])
    parser.add_argument('--sources',nargs='+',choices=('full','partial'),default=['full','partial'])
    parser.add_argument('--seeds',type=int,default=5)
    parser.add_argument('--iterations',type=int,default=110)
    parser.add_argument('--workers',type=int,default=3)
    parser.add_argument('--finalists',type=int,default=2)
    parser.add_argument('--late',action='store_true')
    args = parser.parse_args()
    if min(args.seeds,args.iterations,args.workers,args.finalists)<=0:
        parser.error('Use positive search budgets')
    run(args)
