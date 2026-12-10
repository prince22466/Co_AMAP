"""Use area-preserving sheared walls to rearrange complete or one-short packings."""

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import ctypes
from decimal import Decimal
import json
from pathlib import Path
from time import perf_counter

import numpy as np
from scipy.optimize import minimize

from autoresearch.common.geometry import groups, save_candidates
from autoresearch.common.polish import CLEARANCE, decimal_rows, spans
from autoresearch.temp2.search_gpu import recenter
from autoresearch.temp4.tighten_roundtrip import evaluate_transports
from autoresearch.temp5.balanced_sizes import SizePressure, references, signature
from autoresearch.temp5.graft_augment_seeds import ALTERNATES
from autoresearch.temp5.grow_insertions import cavities
from autoresearch.temp5.refit import assess, float_side, refine
from autoresearch.temp5.setup import ROOT, targets


class ShearPressure(SizePressure):
    def __init__(self, path):
        super().__init__(path)
        self.sheared = self.library.packing_shear_energy
        self.sheared.argtypes = [self.pointer,self.pointer,ctypes.c_int,ctypes.c_double,
                                 ctypes.c_double,ctypes.c_double,ctypes.c_double,self.pointer,self.pointer]
        self.sheared.restype = ctypes.c_double

    def shear(self, pose, sizes, box, shear):
        gradient = np.empty_like(pose)
        maximum = ctypes.c_double()
        def pointer(array):
            return array.ctypes.data_as(self.pointer)
        value = self.sheared(pointer(pose),pointer(sizes),len(sizes),box,*shear,
                             CLEARANCE,pointer(gradient),ctypes.byref(maximum))
        return value,gradient,maximum.value

    def settle(self, pose, sizes, box, shear, iterations):
        def loss(state):
            return self.shear(state,sizes,box,shear)[:2]
        result = minimize(loss,np.ascontiguousarray(pose).ravel(),jac=True,method='L-BFGS-B',
                          options={'maxiter':iterations,'gtol':9e-11,'ftol':3e-15,'maxls':32})
        return result.x.reshape(-1,3),int(result.nfev)


def matrix(x,y):
    return np.array([[1.+x*y,x],[y,1.]])


def inverse(x,y):
    return np.array([[1.,-x],[-y,1.+x*y]])


def naive(pose,sizes,box,shear):
    # Project actual vertices onto the wall normals and square edge normals.
    corners = np.array([[-1,-1],[-1,1],[1,-1],[1,1]])
    c,s = np.cos(pose[:,2]),np.sin(pose[:,2])
    basis = np.stack((np.column_stack((c,s)),np.column_stack((-s,c))),axis=1)
    offsets = (corners@basis)*sizes[:,None,None]/2
    points = pose[:,None,:2]+offsets
    forms = inverse(*shear)
    norms = np.linalg.norm(forms,axis=1)
    projected = (points-box/2)@forms.T
    walls = np.maximum(0.,np.stack((-projected.min(axis=1)-box/2,projected.max(axis=1)-box/2))/norms)
    pairs = []
    for i in range(len(pose)):
        for j in range(i):
            directions = np.vstack((basis[i],basis[j])).T
            a,b = points[i]@directions,points[j]@directions
            deficits = np.minimum(a.max(axis=0)-b.min(axis=0),b.max(axis=0)-a.min(axis=0))
            pairs.append(max(0.,float(min(deficits))+CLEARANCE))
    violations = np.r_[walls.ravel(),pairs]
    return float(violations@violations),float(max(violations))


def controls(library):
    native = ShearPressure(library)
    rng = np.random.default_rng(814691)
    baseline = np.array([[.50,.59,.19],[1.31,.93,-.33],[2.13,1.54,.08],[1.38,1.77,.35],[.68,1.99,-.14]])
    probes = np.eye(baseline.size)*2e-7
    for trial in range(36):
        pose = baseline+rng.normal(0.,.052,baseline.shape)
        sizes = rng.uniform(.72,1.04,len(pose))
        box = rng.uniform(2.16,2.52)
        shear = tuple(rng.uniform(-.18,.18,2))
        np.testing.assert_allclose(matrix(*shear)@inverse(*shear),np.eye(2),rtol=0.,atol=8e-16)
        if trial%3==0:
            normal,g,_,worst = native.evaluate(pose.ravel(),sizes,box)
            new = native.shear(pose.ravel(),sizes,box,(0.,0.))
            for a,b in zip((normal,g,worst),new,strict=True):
                np.testing.assert_array_equal(a,b)
        loss,gradient,maximum = native.shear(pose.ravel(),sizes,box,shear)
        np.testing.assert_allclose((loss,maximum),naive(pose,sizes,box,shear),rtol=0.,atol=2e-14)
        if trial<24:
            expected = [(native.shear(pose.ravel()+step,sizes,box,shear)[0]-
                         native.shear(pose.ravel()-step,sizes,box,shear)[0])/4e-7 for step in probes]
            np.testing.assert_allclose(gradient,expected,rtol=0.,atol=4e-8)
    return dict(explicit_layouts=36,position_angle_derivatives=24*len(probes),zero_shear_checks=12)


def shear_points(index,progress,late):
    span = (.016,.031,.053)[(index//2)%3]*(.85 if late else 1.)
    sign = -1. if index%4>=2 else 1.
    if progress==0. or progress==1.:
        return (0.,0.)
    angle = np.pi*progress
    if index%2==0:
        primary = sign*span*np.sin(angle)**1.4
        return (primary,0.) if index%4==0 else (0.,primary)
    return sign*span*np.sin(2*angle)*np.sin(angle),-sign*span*np.sin(angle)**2*.81


def transport(pose,old_box,new_box,old_shear,new_shear,shift):
    transform = (new_box/old_box)*(matrix(*new_shear)@inverse(*old_shear))
    origin = pose[:,:2]-old_box/2
    pose[:,:2] = origin+shift*(origin@transform.T-origin)+new_box/2


def search(job):
    n,source,index,profile,base,site,target,incumbent,library,iterations,late = job
    native = ShearPressure(library)
    clock = perf_counter()
    rng = np.random.default_rng(425443+161*n+1993*index)
    starting = max(incumbent,float(max(spans(base))))+(.027,.064,.11)[index%3]
    ending = incumbent+.004 if late else target
    pose = recenter(base,starting)
    if site is not None:
        capacity,seat = site
        offset = pose[0,:2]-recenter(base,target)[0,:2]
        pose = np.vstack((pose,np.r_[seat[:2]+offset,seat[2]]))
    pose += rng.normal(0.,(.012,.024,.044)[index%3],pose.shape)*[1.,1.,1.24]
    last_box,last_shear = starting,(0.,0.)
    trace = []
    for step,progress in enumerate((0.,.10,.20,.31,.41,.51,.61,.71,.80,.88,.95,1.)):
        box = ending+(starting-ending)*(1.-progress)**1.58
        scheduled = shear_points(index,progress,late) if profile!='control' else (0.,0.)
        walls = scheduled if profile=='walls' else (0.,0.)
        transport(pose,last_box,box,last_shear,scheduled,.64)
        widths = np.ones(n)
        if site is not None:
            widths[-1] = 1.-(1.-np.clip(capacity,.48,.86))*max(0.,1.-progress/.91)**1.25
        pose,count = native.settle(pose,widths,box,walls,iterations if step<10 else 2*iterations)
        loss,_,worst = native.shear(pose.ravel(),widths,box,walls)
        trace.append(dict(box=box,shear=walls,transport=scheduled,inserted_side=float(widths[-1]),
                          worst=worst,loss=loss,evaluations=count))
        last_box,last_shear = box,scheduled
    side,safe = float_side(pose)
    pose,(violation,loss) = assess(native,pose,target)
    updated = pose if site is None else pose[:-1]
    row = dict(n=n,source=source,index=index,profile=profile,partial=site is not None,
               worst=violation,loss=loss,estimated_side=side if np.isfinite(side) else None,
               contact_changes=len(signature(base)^signature(updated)),trace=trace,seconds=perf_counter()-clock)
    return row,pose,safe


def finalists(job):
    row,pose,safe,library,target,incumbent = job
    n = row['n']
    outcomes = []
    if safe is not None:
        coords = list(decimal_rows(safe))
        outcomes.append(('screen',coords,evaluate_transports(n,coords)))
    result,repaired,_ = refine(library,(n,row['source'],row['index']),pose,target,incumbent)
    if repaired is not None:
        coords = list(decimal_rows(repaired))
        outcomes.append(('refit',coords,evaluate_transports(n,coords)))
    return row,outcomes,result[3]


def propose(args, specs, source_table, predecessor, target, incumbent, library):
    for n in specs:
        if 'full' in args.sources:
            for source,coords in references(n,source_table):
                base = np.asarray(coords,dtype=float)
                for index in range(args.seeds):
                    for profile in args.profiles:
                        yield n,source,index,profile,base,None,target[n],float(incumbent[n]),library,args.iterations,args.late
        if 'partial' in args.sources:
            paths = [('predecessor',predecessor[n-1]),('alternate',dict(groups(ALTERNATES[n]))[n-1])]
            if n==738:
                paths.append(('new_border',dict(groups(ROOT/'dec10_family_border/border_0/partial_738.csv'))[n-1]))
            for source,coords in paths:
                base = np.asarray(coords,dtype=float)
                locations = list(cavities(recenter(base,target[n]),target[n],args.seeds,spacing=.68))
                for index,site in enumerate(locations):
                    for profile in args.profiles:
                        yield n,source,index,profile,base,site,target[n],float(incumbent[n]),library,args.iterations,args.late


def run(args, control_fn=controls, search_fn=search, propose_fn=propose):
    library = args.library.resolve()
    tests = control_fn(library)
    specs = {int(row['n']):row for row in targets() if int(row['n']) in args.sizes}
    source_table = dict(groups(ROOT/'incumbent.csv'))
    predecessor = dict(groups(ROOT/'predecessors.csv'))
    target = {n:float(row['published_side'])-3e-7 for n,row in specs.items()}
    best = {n:Decimal(row['incumbent_side']) for n,row in specs.items()}
    args.output.mkdir(parents=True,exist_ok=False)
    cases = list(propose_fn(args,specs,source_table,predecessor,target,best,library))
    screened,checked = [],[]
    improvements = {}
    with ProcessPoolExecutor(max_workers=args.workers) as pool, \
            (args.output/'trials.jsonl').open('x',encoding='utf-8') as file:
        running = [pool.submit(search_fn,job) for job in cases]
        for done,future in enumerate(as_completed(running),1):
            row,pose,safe = future.result()
            file.write(json.dumps(row)+'\n')
            file.flush()
            screened.append((row,pose,safe))
            if done%12==0 or done==len(cases):
                print(f'Completed {done}/{len(cases)} packing paths',flush=True)
        selected = []
        for n in specs:
            for profile in args.profiles:
                options = [item for item in screened if item[0]['n']==n and item[0]['profile']==profile]
                by_side = sorted((item for item in options if item[2] is not None),
                                 key=lambda item:item[0]['estimated_side'])
                by_error = sorted(options,key=lambda item:(item[0]['worst'],item[0]['loss']))
                visited = set()
                for row,pose,safe in [*by_side[:1],*by_error]:
                    recipe = row['source'],row['index']
                    if recipe not in visited:
                        visited.add(recipe)
                        selected.append((row,pose,safe,library,target[n],float(best[n])))
                    if len(visited)==args.finalists:
                        break
        for future in as_completed([pool.submit(finalists,job) for job in selected]):
            row,outcomes,worst = future.result()
            n = row['n']
            checked.append(dict(n=n,source=row['source'],index=row['index'],profile=row['profile'],
                                refit_worst=worst,checks=[(stage,checks) for stage,_,checks in outcomes]))
            for stage,coords,checks in outcomes:
                sides = [value['side'] for value in checks.values()]
                if all(sides):
                    side = max(map(Decimal,sides))
                    label = f"{row['source']}_{row['index']}_{row['profile']}_{stage}"
                    save_candidates(args.output/f'closest_{n}_{label}.csv',{n:coords})
                    if float(side)<float(best[n]) or side<=Decimal(specs[n]['published_side'])<best[n]:
                        best[n] = side
                        improvements[n] = coords
                        save_candidates(args.output/'verified_improvements.csv',improvements)
                        print(f'n={n}: v20 accepted {side}',flush=True)
    result = dict(controls=tests,paths=len(cases),refits=len(selected),checked=checked,
                  best={n:str(side) for n,side in best.items()})
    (args.output/'result.json').write_text(json.dumps(result,indent=2)+'\n',encoding='utf-8')


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output',type=Path)
    parser.add_argument('--library',type=Path,default=ROOT/'shear_pressure.dll')
    parser.add_argument('--sizes',nargs='+',choices=(456,738,794),default=[456,738,794],type=int)
    parser.add_argument('--profiles',nargs='+',choices=('walls','field','control'),default=['walls','field','control'])
    parser.add_argument('--sources',nargs='+',choices=('full','partial'),default=['full','partial'])
    parser.add_argument('--seeds',type=int,default=6)
    parser.add_argument('--iterations',type=int,default=100)
    parser.add_argument('--workers',type=int,default=3)
    parser.add_argument('--finalists',type=int,default=2)
    parser.add_argument('--late',action='store_true')
    args = parser.parse_args()
    if min(args.seeds,args.iterations,args.workers,args.finalists)<=0:
        parser.error('Use positive search budgets')
    run(args)
