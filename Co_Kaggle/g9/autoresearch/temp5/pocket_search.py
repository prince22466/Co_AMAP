"""Rearrange square packings with temporary piecewise-linear wall offsets."""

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
from autoresearch.temp5.balanced_sizes import SizePressure, signature
from autoresearch.temp5.refit import assess, float_side, refine
from autoresearch.temp5.setup import ROOT, targets


class PocketPressure(SizePressure):
    def __init__(self,path,adapt=False):
        super().__init__(path)
        self.pocket_pressure = self.library.packing_pocket_energy
        self.pocket_pressure.argtypes = [self.pointer,self.pointer,ctypes.c_int,ctypes.c_double,ctypes.c_double,
                                         self.pointer,ctypes.c_int,self.pointer,self.pointer,self.pointer]
        self.pocket_pressure.restype = ctypes.c_double
        if adapt:
            self.wall_pressure = self.library.packing_pocket_gradient
            self.wall_pressure.argtypes = [*self.pocket_pressure.argtypes,self.pointer]
            self.wall_pressure.restype = ctypes.c_double

    def pocket(self,pose,sizes,box,walls):
        gradient = np.empty_like(pose)
        size_gradient = np.empty_like(sizes)
        worst = ctypes.c_double()
        walls = np.ascontiguousarray(walls,dtype=float)
        energy = self.pocket_pressure(pose.ctypes.data_as(self.pointer),sizes.ctypes.data_as(self.pointer),len(sizes),
                                      box,CLEARANCE,walls.ctypes.data_as(self.pointer),walls.shape[1],
                                      gradient.ctypes.data_as(self.pointer),size_gradient.ctypes.data_as(self.pointer),
                                      ctypes.byref(worst))
        return energy,gradient,size_gradient,worst.value

    def variable(self,pose,sizes,box,walls):
        gradient = np.empty_like(pose)
        size_gradient = np.empty_like(sizes)
        wall_gradient = np.empty_like(walls)
        worst = ctypes.c_double()
        energy = self.wall_pressure(pose.ctypes.data_as(self.pointer),sizes.ctypes.data_as(self.pointer),len(sizes),
                                    box,CLEARANCE,walls.ctypes.data_as(self.pointer),walls.shape[1],
                                    gradient.ctypes.data_as(self.pointer),size_gradient.ctypes.data_as(self.pointer),
                                    ctypes.byref(worst),wall_gradient.ctypes.data_as(self.pointer))
        return energy,gradient,wall_gradient


def wall_shape(center,grid):
    outward = np.maximum(0.,1.-abs(grid-center)/.215)**2
    inward_center = .76 if center<.5 else .24
    inward = np.maximum(0.,1.-abs(grid-inward_center)/.235)**2
    curve = outward-inward*outward.sum()/inward.sum()
    return curve/max(abs(curve))


def outline(anchor,width,amplitude,phase,variant):
    grid = np.linspace(0.,1.,25)
    walls = np.zeros((4,len(grid)))
    if variant=='control' or amplitude==0.:
        return walls
    fx,fy = np.clip(anchor/width,.21,.79)
    xwall = int(anchor[0]>=width/2)
    ywall = 2+int(anchor[1]>=width/2)
    if variant=='moving':
        shift = .22*(2.*phase-1.)
        walls[xwall] = wall_shape(np.clip(fy+shift,.22,.78),grid)
        walls[ywall] = wall_shape(np.clip(fx-shift,.22,.78),grid)
        walls[1-xwall] = .42*wall_shape(np.clip(1.-fy-shift,.22,.78),grid)
        walls[5-ywall] = .42*wall_shape(np.clip(1.-fx+shift,.22,.78),grid)
    else:
        walls[xwall] = wall_shape(np.clip(fy,.22,.78),grid)
        walls[ywall] = wall_shape(np.clip(fx,.22,.78),grid)
    return amplitude*walls


def projected(values,per_wall):
    values = np.asarray(values,dtype=float).reshape(4,-1)
    return values-values.mean(axis=1,keepdims=True) if per_wall else values-values.mean()


def variable_loss(native,pose,sizes,box,raw_walls,preferred,per_wall):
    walls = np.zeros_like(preferred)
    walls[:,1:-1] = projected(raw_walls,per_wall)
    score,gradient,wall_gradient = native.variable(pose,sizes,box,walls)
    deviation = walls-preferred
    curvature = np.diff(walls,n=2,axis=1)
    score += .003*float(np.sum(deviation**2))+.012*float(np.sum(curvature**2))
    wall_gradient += .006*deviation
    wall_gradient[:,:-2] += .024*curvature
    wall_gradient[:,1:-1] -= .048*curvature
    wall_gradient[:,2:] += .024*curvature
    return score,np.r_[gradient,projected(wall_gradient[:,1:-1],per_wall).ravel()],walls


def controls(native):
    profile = np.zeros((4,9))
    profile[1] = np.array([0.,0.,.03,.04,-.05,.04,.03,0.,0.])
    straight = np.array([1.51,1.01,0.])
    val,grad,_,error = native.pocket(straight,np.ones(1),2.,profile)
    np.testing.assert_allclose((val,grad[0],error),(.06**2,.12,.06),atol=2e-15,rtol=0.)
    position = np.array([.48,.63,.183,1.82,1.51,-.272,.78,1.96,.367])
    widths = np.array([.99,1.,.817])
    old = native.evaluate(position,widths,2.1)
    current = native.pocket(position,widths,2.1,np.zeros((4,25)))
    for now,before in zip(current,old,strict=True):
        np.testing.assert_array_equal(now,before)
    rng = np.random.default_rng(413354)
    cases = 0
    for variant in ('corner','moving'):
        for _ in range(10):
            state = np.r_[position+rng.normal(0.,.045,len(position)),widths+rng.normal(0.,.02,len(widths))]
            walls = outline(np.array([1.68,.74]),2.1,.24,.64,variant)
            np.testing.assert_allclose(walls.sum(axis=1),0.,atol=1e-14,rtol=0.)

            def cost(z):
                value,position_grad,width_grad,_ = native.pocket(z[:9],z[9:],2.1,walls)
                return value,np.r_[position_grad,width_grad]

            probes = np.eye(len(state))*1e-7
            measured = [(cost(state+probe)[0]-cost(state-probe)[0])/2e-7 for probe in probes]
            np.testing.assert_allclose(cost(state)[1],measured,atol=7e-8,rtol=0.)
            cases += len(state)
    return cases


def adaptive_controls(native):
    pose = np.array([.56,.54,.173,1.56,1.64,.207])
    sizes = np.array([.995,.954])
    preferred = outline(np.array([1.51,.76]),2.05,.17,.40,'moving')
    initial = preferred[:,1:-1].ravel()
    for per_wall in (True,False):
        _,gradient,walls = variable_loss(native,pose,sizes,2.05,initial,preferred,per_wall)
        if per_wall:
            np.testing.assert_allclose(walls.sum(axis=1),0.,atol=1e-14,rtol=0.)
        np.testing.assert_allclose(walls.sum(),0.,atol=1e-14,rtol=0.)
        z = np.r_[pose,initial]

        def loss(state):
            return variable_loss(native,state[:len(pose)],sizes,2.05,state[len(pose):],preferred,per_wall)[0]

        measured = [(loss(z+step)-loss(z-step))/4e-7 for step in np.eye(len(z))*2e-7]
        np.testing.assert_allclose(gradient,measured,atol=1e-8,rtol=0.)
    return 2*len(z)


def optional_starts(paths,specs):
    selected = {n:[] for n in specs}
    for path in paths:
        with (path.parent/'trials.jsonl').open(encoding='utf-8') as journal:
            records = {r['index']:r for r in map(json.loads,journal)}
        with np.load(path) as arrays:
            for key in arrays.files:
                _,amount,index = key.split('_')
                n = int(amount)
                if n not in specs:
                    continue
                row = records[int(index)]
                pose = arrays[key]
                widths = np.ones(n)
                widths[-1] = row['size']
                for tile,width in row.get('helper_sizes',[]):
                    widths[tile] = width
                deficit = float(n-widths@widths)
                selected[n].append((deficit,f'{path.parent.name}/{index}',pose,widths))
    return selected


def anchor_point(pose,width,recipe,partial):
    if partial:
        return pose[-1,:2].copy()
    tilt = abs(np.sin(2.*pose[:,2]))
    boundary = np.minimum(pose[:,:2],width-pose[:,:2]).min(axis=1)
    ranked = np.argsort(-(tilt+.14)*np.exp(-boundary/4.0),kind='stable')
    representatives = []
    for i in ranked:
        center = pose[i,:2]
        if all(np.linalg.norm(center-previous)>width/5. for previous in representatives):
            representatives.append(center)
            if len(representatives)==4:
                break
    return representatives[recipe%len(representatives)].copy()


def trial(job):
    n,index,source,pose,widths,target,before,variant,amount,recipe,iterations,near = job
    clock = perf_counter()
    adaptive = variant.startswith('adaptive')
    library = 'pocket_pressure_adaptive.dll' if adaptive else 'pocket_pressure.dll'
    native = PocketPressure(ROOT/library,adapt=adaptive)
    partial = bool(np.any(widths<1.-2e-8))
    side = max(float(max(spans(pose))),before) if not partial else target+.023
    high = side+(.025 if near else .010)
    ending = before+.0015 if near else target
    current = recenter(pose,high)
    anchor = anchor_point(current,high,recipe,partial)
    rng = np.random.default_rng(913712+n*101+recipe*2707)
    current += rng.normal(0.,.014,pose.shape)*[1.,1.,.68] if recipe else 0.
    trace = []
    previous = None
    open_pose = None
    for progress in (0.,.14,.29,.45,.61,.77,.91,1.):
        box = ending+(high-ending)*(1.-progress)**1.37
        strength = amount*np.sin(np.pi*(.10+.90*progress))**2 if progress<1. else 0.
        walls = outline(anchor,high,strength,progress,'moving' if adaptive else variant)
        sizes = np.ascontiguousarray(np.sqrt(1.-(1.-widths**2)*(1.-progress)))
        options = {'maxiter':iterations if progress<1. else 3*iterations,'gtol':1e-10,'ftol':1e-16,'maxls':32}
        if adaptive and strength:
            coords = current.size
            cap = strength*.5
            sample = (walls if previous is None else previous)[:,1:-1].ravel()
            variables = np.r_[current.ravel(),np.clip(sample,-cap,cap)]
            bounds = [(None,None)]*coords+[(-cap,cap)]*len(sample)
            per_wall = variant=='adaptive_local'

            def cost(z):
                return variable_loss(native,z[:coords],sizes,box,z[coords:],walls,per_wall)[:2]

            result = minimize(cost,variables,method='L-BFGS-B',jac=True,bounds=bounds,options=options)
            _,_,previous = variable_loss(native,result.x[:coords],sizes,box,result.x[coords:],walls,per_wall)
            current = result.x[:coords].reshape(-1,3)
            walls = previous
        else:

            def loss(state):
                return native.pocket(state,sizes,box,walls)[:2]

            result = minimize(loss,current.ravel(),method='L-BFGS-B',jac=True,options=options)
            current = result.x.reshape(-1,3)
        _,_,_,error = native.pocket(current.ravel(),sizes,box,walls)
        trace.append(dict(progress=progress,side=float(box),pocket=float(np.max(abs(walls))),violation=error,
                          evaluations=int(result.nfev),area=float(sizes@sizes),
                          wall_offsets_integral=walls.sum(axis=1).tolist()))
        if progress==.77 and not partial:
            open_pose = current.copy()
    short,safe = float_side(current)
    target_pose,(violation,energy) = assess(native,current,target)
    return dict(n=n,index=index,source=source,mode=variant,recipe=recipe,amplitude=amount,partial=partial,
                anchor=anchor.tolist(),side=float(short) if np.isfinite(short) else None,violation=violation,
                energy=energy,contact_changes=len(signature(pose)^signature(current)),trace=trace,
                seconds=perf_counter()-clock),target_pose,safe,open_pose


def refit(job):
    row,start,safe,box,before,library = job
    n,index = row['n'],row['index']
    detail,repaired,_ = refine(library,(n,row['source'],index),start,box,before)
    return row,detail,safe,repaired


def run(args):
    derivatives = controls(PocketPressure(ROOT/'pocket_pressure.dll'))
    if any(mode.startswith('adaptive') for mode in args.modes):
        derivatives += adaptive_controls(PocketPressure(ROOT/'pocket_pressure_adaptive.dll',adapt=True))
    specs = {int(r['n']):r for r in targets() if int(r['n']) in args.sizes}
    best = {n:Decimal(r['incumbent_side']) for n,r in specs.items()}
    sources = {n:[] for n in specs}
    if not args.only_partial:
        for path in [ROOT/'incumbent.csv',*args.seeds]:
            for n,coords in groups(path):
                if n in specs:
                    sources[n].append((path.as_posix(),np.asarray(coords,dtype=float),np.ones(n)))
    for n,offers in optional_starts(args.checkpoints,specs).items():
        ordered = sorted(offers,key=lambda item:(item[0],item[1]))
        sources[n].extend((source,pose,widths) for _,source,pose,widths in ordered[:args.partial_seeds])
    missing = {n for n,placements in sources.items() if not placements}
    if missing:
        raise ValueError(f'Provide at least one seed for sizes {sorted(missing)}')
    args.output.mkdir(parents=True,exist_ok=False)
    jobs = []
    for n,batch in sources.items():
        before = float(best[n])
        box = float(specs[n]['published_side'])-6e-7
        for source,pose,widths in batch:
            for recipe in range(args.recipes):
                for shape in args.modes:
                    for amount in [0.] if shape=='control' else args.amplitudes:
                        jobs.append((n,len(jobs),source,pose,widths,box,before,shape,amount,recipe,args.iterations,args.near))
    checked = []
    cases = []
    open_shapes = {}
    wins = {}
    library = (ROOT/'grow_energy.dll').resolve()
    with ProcessPoolExecutor(max_workers=args.workers) as pool, \
            (args.output/'trials.jsonl').open('x',encoding='utf-8') as journal:
        pending = [pool.submit(trial,job) for job in jobs]
        for done,future in enumerate(as_completed(pending),1):
            row,pose,safe,open_pose = future.result()
            cases.append((row,pose,safe))
            if args.save_opens and open_pose is not None:
                open_shapes[f"case_{row['n']}_{row['index']}"] = open_pose
            journal.write(json.dumps(row)+'\n')
            journal.flush()
            if done%12==0 or done==len(jobs):
                print(f'Screened {done}/{len(jobs)} wall-deformation paths',flush=True)
        if args.save_opens:
            np.savez_compressed(args.output/'open_shapes.npz',**open_shapes)
        rest = []
        for n in specs:
            before = float(best[n])
            target = before-.0002 if args.near else float(specs[n]['published_side'])-6e-7
            for mode in args.modes:
                subset = [r for r in cases if r[0]['n']==n and r[0]['mode']==mode]
                subset.sort(key=lambda r:((r[0]['side'] or np.inf) if args.near else r[0]['violation'],
                                          r[0]['energy'],r[0]['index']))
                for row,pose,safe in subset[:args.finalists]:
                    rest.append(pool.submit(refit,(row,pose,safe,target,before,library)))
        for future in as_completed(rest):
            row,detail,safe,repaired = future.result()
            n,index = row['n'],row['index']
            for stage,pose in (('screen',safe),('refit',repaired)):
                coords = list(decimal_rows(pose)) if pose is not None else None
                checks = evaluate_transports(n,coords) if coords is not None else None
                checked.append(dict(n=n,index=index,mode=row['mode'],source=row['source'],stage=stage,
                                    violation=detail[3],additional_lps=detail[-1],checks=checks))
                if checks and all(c['side'] for c in checks.values()):
                    side = max(Decimal(c['side']) for c in checks.values())
                    save_candidates(args.output/f'closest_{n}_{index}_{stage}.csv',{n:coords})
                    if side<best[n]:
                        best[n] = side
                        wins[n] = coords
                        save_candidates(args.output/'verified_improvements.csv',wins)
                        print(f'n={n}: v20 accepted {side}',flush=True)
    output = dict(paths=len(jobs),refits=len(rest),stored_open_shapes=len(open_shapes),derivatives_checked=derivatives,checked=checked,
                  best={n:str(side) for n,side in best.items()})
    (args.output/'result.json').write_text(json.dumps(output,indent=2)+'\n',encoding='utf-8')


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output',type=Path)
    parser.add_argument('--sizes',nargs='+',choices=(456,738,794),default=[456,738,794],type=int)
    parser.add_argument('--seeds',type=Path,nargs='+',default=[])
    parser.add_argument('--checkpoints',type=Path,nargs='+',default=[])
    parser.add_argument('--only-partial',action='store_true')
    parser.add_argument('--partial-seeds',type=int,default=2)
    parser.add_argument('--modes',nargs='+',choices=('control','corner','moving','adaptive_local','adaptive_global'),
                        default=['control','corner','moving'])
    parser.add_argument('--amplitudes',nargs='+',type=float,default=[.12,.24])
    parser.add_argument('--recipes',type=int,default=2)
    parser.add_argument('--iterations',type=int,default=130)
    parser.add_argument('--finalists',type=int,default=2)
    parser.add_argument('--workers',type=int,default=4)
    parser.add_argument('--near',action='store_true')
    parser.add_argument('--save-opens',action='store_true',help='Save temporary full layouts before restoring square walls')
    args = parser.parse_args()
    if min(args.partial_seeds,args.recipes,args.iterations,args.finalists,args.workers)<1 or min(args.amplitudes)<0.:
        parser.error('Use positive search budgets and nonnegative amplitudes')
    if args.only_partial and not args.checkpoints:
        parser.error('--only-partial requires --checkpoints')
    run(args)
