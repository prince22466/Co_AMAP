"""Compact the full packings with exact contact constraints and persistent multipliers."""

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
from scipy.spatial import cKDTree

from autoresearch.common.contact_lp import Contacts
from autoresearch.common.geometry import groups, save_candidates
from autoresearch.common.polish import decimal_rows, normalize, pair_geometry, spans
from autoresearch.temp2.search_gpu import Pressure, recenter
from autoresearch.temp4.tighten_roundtrip import evaluate_transports
from autoresearch.temp5.rotating_contacts import contact_faces
from autoresearch.temp5.setup import ROOT, targets


GAP = 3e-12
SIDE_SCALE = 6.
TEMPERATURE = (.002,.001,.0004,.00012,.00004,0.,0.,0.,0.,0.)


class AugmentedPressure(Pressure):
    def __init__(self,path):
        super().__init__(path)
        self.augmented = self.library.augmented_contacts
        self.int_pointer = ctypes.POINTER(ctypes.c_int)
        self.augmented.argtypes = [self.pointer,ctypes.c_int,ctypes.c_double,self.int_pointer,ctypes.c_int,
                                   ctypes.c_int,ctypes.c_int,ctypes.c_int,ctypes.c_double,self.pointer,
                                   ctypes.c_double,ctypes.c_double,ctypes.c_double,self.pointer,self.pointer]
        self.augmented.restype = ctypes.c_double

    def evaluate(self,pose,box,pairs,branch,multipliers,penalty,temperature,clearance=GAP):
        index,alternate,primary,dip = branch
        gradient = np.empty(3*len(pose)+1)
        residual = np.empty_like(multipliers)
        value = self.augmented(pose.ctypes.data_as(self.pointer),len(pose),box,
                               pairs.ctypes.data_as(self.int_pointer),len(pairs),index,alternate,primary,dip,
                               multipliers.ctypes.data_as(self.pointer),penalty,clearance,temperature,
                               gradient.ctypes.data_as(self.pointer),residual.ctypes.data_as(self.pointer))
        return value,gradient,residual


def open_clearances(pose):
    i,j,*_,dots,_,support = pair_geometry(pose,1.42)
    if not len(i):
        return normalize(pose)
    projection = np.max(abs(dots),axis=1)
    if min(projection)<.55:
        return None
    scale = max(1.,np.max((support+GAP)/projection))
    if scale>1.004:
        return None
    safe = pose.copy()
    safe[:,:2] *= scale
    return normalize(safe)


def choices(pose,count):
    i,j,_,_,_,relative,gap,primary,other,reach,_ = contact_faces(pose,.19,.12)
    rows = np.arange(len(i))
    separation = gap[rows,primary]
    alternative = gap[rows,other]
    candidates = np.flatnonzero((separation<.075)&(alternative>-.28)&(alternative+reach[rows,other]>=0.))
    model = Contacts(pose,.12)
    fixed = model.lp(1.)
    impacts = dict(zip(zip(model.i,model.j),abs(fixed.ineqlin.marginals[:len(model.i)]))) if fixed.success else {}
    ordered = sorted(candidates,key=lambda k:-(.04+abs(np.sin(2*relative[k]))+4*impacts.get((i[k],j[k]),0.)) /
                     (.025+abs(separation[k])+abs(alternative[k])))
    pivots = []
    for k in ordered:
        midpoint = (pose[i[k],:2]+pose[j[k],:2])/2
        if all(np.linalg.norm(midpoint-previous)>1.9 for previous in pivots):
            pivots.append(midpoint)
            yield int(i[k]),int(j[k]),int(other[k]),int(primary[k])
            if len(pivots)>=count:
                break


def solve(job):
    n,label,index,pose,target,before,assigned,profile,library = job
    start = perf_counter()
    native = AugmentedPressure(library)
    lo_box = target-.002
    hi_box = max(before,float(max(spans(pose))))+.022
    initial_box = max(before,float(max(spans(pose))))+.003
    pose = recenter(pose,initial_box)
    move = .20 if profile==0 else .30
    radius = np.sqrt(2)+2*move+1e-7
    pairs = cKDTree(pose[:,:2]).query_pairs(radius,p=np.inf,output_type='ndarray').astype(np.int32)
    branch = (-1,-1,-1,0.)
    if assigned is not None:
        i,j,alternate,original = assigned
        row = np.flatnonzero((pairs[:,0]==i)&(pairs[:,1]==j))
        branch = (int(row[0]),alternate,original,(.018,.04)[profile])
    upper = np.r_[pose.ravel()+np.tile([move,move,.18],n),(hi_box-target)*SIDE_SCALE]
    lower = np.r_[pose.ravel()-np.tile([move,move,.18],n),(lo_box-target)*SIDE_SCALE]
    state = np.r_[pose.ravel(),(initial_box-target)*SIDE_SCALE]
    limits = list(zip(lower,upper,strict=True))
    multipliers = np.zeros(len(pairs)+4*n+(assigned is not None))
    penalty = (55.,150.)[profile]
    previous = np.inf
    best_side = np.inf
    best = None
    stages = []
    for stage,temperature in enumerate(TEMPERATURE):
        tau = temperature*(.5 if profile else 1.)

        def loss(state):
            box = target+state[-1]/SIDE_SCALE
            coords = state[:-1].reshape(n,3)
            value,gradient,_ = native.evaluate(coords,box,pairs,branch,multipliers,penalty,tau)
            gradient[-1] = (gradient[-1]+1)/SIDE_SCALE
            return value+box-target,gradient

        result = minimize(loss,state,method='L-BFGS-B',jac=True,bounds=limits,
                          options={'maxiter':170 if stage<4 else 310,'maxls':32,'ftol':4e-17,'gtol':3e-11})
        state = result.x
        box = target+state[-1]/SIDE_SCALE
        coords = state[:-1].reshape(n,3)
        _,_,residual = native.evaluate(coords,box,pairs,branch,multipliers,penalty,tau)
        violation = float(max(0.,max(residual)))
        crossing = float(residual[-1]) if assigned is not None else None
        verified_shape = open_clearances(coords)
        length = float(max(spans(verified_shape))) if verified_shape is not None else None
        if length is not None and length<best_side:
            best_side,best = length,verified_shape
        stages.append((box,violation,crossing,length,int(result.nit),penalty))
        multipliers = np.maximum(0.,multipliers+penalty*residual)
        if violation>max(previous*.76,5e-8):
            penalty = min(penalty*3.1,90000.)
        previous = violation
    row = n,label,index,profile,assigned,stages[-1][0],stages[-1][1],stages[-1][2],best_side,perf_counter()-start
    return row,best,stages


def run(args):
    specs = {int(row['n']):row for row in targets()}
    chosen = set(args.sizes or specs)
    if chosen-specs.keys():
        raise ValueError('Select sizes from the Temp 5 targets')
    original = dict(groups(ROOT/'incumbent.csv'))
    with (ROOT/'results.csv').open(encoding='utf-8',newline='') as file:
        alternates = {int(row['n']):row['alternate_source'] for row in csv.DictReader(file)}
    library = args.library.resolve()
    jobs = []
    for n in sorted(chosen):
        spec = specs[n]
        target,before = float(spec['published_side']),float(spec['incumbent_side'])
        seeds = [('incumbent',original[n])]
        if alternates.get(n):
            seeds.append(('verified_alternate',dict(groups(Path(alternates[n])))[n]))
        for label,rows in seeds:
            pose = normalize(np.asarray(rows,dtype=float))
            candidates = [None,*choices(pose,args.branches)]
            for assigned in candidates:
                for profile in (0,1):
                    jobs.append((n,label,len(jobs),pose,target,before,assigned,profile,library))
    args.output.mkdir(parents=True,exist_ok=False)
    strengths = {n:[] for n in chosen}
    with ProcessPoolExecutor(max_workers=args.workers) as pool, \
            (args.output/'trials.csv').open('x',encoding='utf-8',newline='') as file, \
            (args.output/'stages.jsonl').open('x',encoding='utf-8') as trace:
        writer = csv.writer(file,lineterminator='\n')
        writer.writerow(('n','source','index','profile','forced_contact','last_box','last_violation',
                         'last_crossing_residual','estimated_side','seconds'))
        pending = [pool.submit(solve,job) for job in jobs]
        for done,future in enumerate(as_completed(pending),1):
            row,pose,stages = future.result()
            writer.writerow(row)
            file.flush()
            trace.write(json.dumps({'index':row[2],'stages':stages})+'\n')
            if pose is not None:
                strengths[row[0]].append((row,pose))
            if done%10==0 or done==len(jobs):
                print(f'Finished {done}/{len(jobs)} nonlinear contact refits',flush=True)
    best = {n:Decimal(specs[n]['incumbent_side']) for n in chosen}
    verified = []
    winners = {}
    for n,trials in strengths.items():
        for row,pose in sorted(trials,key=lambda entry:entry[0][8])[:args.finalists]:
            coords = list(decimal_rows(pose))
            checks = evaluate_transports(n,coords)
            verified.append({'n':n,'index':row[2],'forced_contact':row[4],'checks':checks})
            values = [checks[k]['side'] for k in ('decimal','float64_round_trip')]
            if all(values):
                accepted = max(map(Decimal,values))
                save_candidates(args.output/f'closest_{n}_{row[2]}.csv',{n:coords})
                if accepted<best[n]:
                    best[n] = accepted
                    winners[n] = coords
                    save_candidates(args.output/'verified_improvements.csv',winners)
                    print(f'n={n}: v20 and round trip accept side {accepted}',flush=True)
    summary = {'starts':len(jobs),'verified':verified,'best_side':{n:str(side) for n,side in best.items()}}
    (args.output/'result.json').write_text(json.dumps(summary,indent=2)+'\n',encoding='utf-8')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output',type=Path)
    parser.add_argument('--library',type=Path,default=ROOT/'contact_augmented.dll')
    parser.add_argument('--branches',type=int,default=3)
    parser.add_argument('--finalists',type=int,default=4)
    parser.add_argument('--workers',type=int,default=4)
    parser.add_argument('--sizes',nargs='+',type=int)
    args = parser.parse_args()
    if min(args.branches,args.finalists,args.workers)<1:
        parser.error('Positive search budgets are required')
    run(args)
