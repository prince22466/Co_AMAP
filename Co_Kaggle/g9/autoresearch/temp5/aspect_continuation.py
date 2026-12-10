"""Explore area-preserving aspect changes before returning every tile to unit size."""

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

from autoresearch.common.geometry import groups, save_candidates
from autoresearch.common.polish import decimal_rows, spans
from autoresearch.temp2.search_gpu import Pressure, recenter
from autoresearch.temp4.tighten_roundtrip import evaluate_transports
from autoresearch.temp5.contact_duals import open_clearances
from autoresearch.temp5.refit import assess, refine
from autoresearch.temp5.setup import ROOT, targets
from autoresearch.temp5.stress_donors import load_bearing_pairs


class RectangleContacts(Pressure):
    def __init__(self,path):
        super().__init__(path)
        self.int_pointer = ctypes.POINTER(ctypes.c_int)
        self.contacts = self.library.aspect_contacts
        self.contacts.argtypes = [self.pointer,ctypes.c_int,ctypes.c_double,self.int_pointer,ctypes.c_int,
                                  self.pointer,ctypes.c_double,ctypes.c_double,ctypes.c_double,
                                  self.pointer,self.pointer]
        self.contacts.restype = ctypes.c_double

    def evaluate(self,state,n,box,pairs,multipliers,penalty,temperature,gap=3e-10):
        gradient = np.empty(4*n)
        residual = np.empty_like(multipliers)
        value = self.contacts(state.ctypes.data_as(self.pointer),n,box,pairs.ctypes.data_as(self.int_pointer),
                              len(pairs),multipliers.ctypes.data_as(self.pointer),penalty,gap,temperature,
                              gradient.ctypes.data_as(self.pointer),residual.ctypes.data_as(self.pointer))
        return value,gradient,residual


def location_profile(pose,pair,mode):
    i,j = pair
    origin = (pose[i,:2]+pose[j,:2])/2
    jump = pose[j,:2]-pose[i,:2]
    direction = jump/np.linalg.norm(jump)
    tangent = direction[::-1]*[-1.,1.]
    shape = pose[:,:2]-origin
    normal = shape@direction
    along = shape@tangent
    spread = np.exp(-.5*((normal/(2.7 if mode else 1.8))**2+(along/(5.2 if mode else 3.8))**2))
    alignment = np.cos(2*(pose[:,2]-np.arctan2(direction[1],direction[0])))
    return spread,alignment


def solve(job):
    n,index,source,before,target,anchor,direction,profile,library = job
    clock = perf_counter()
    native = RectangleContacts(library)
    frame = recenter(source,before+.025)
    move = .24 if profile==0 else .39
    # This includes every possible contact with |log(aspect half-ratio)| <= 0.21.
    radius = np.sqrt(2*np.cosh(.42))+2*move+1e-7
    pairs = cKDTree(frame[:,:2]).query_pairs(radius,p=np.inf,output_type='ndarray').astype(np.int32)
    spread,alignment = location_profile(frame,anchor,profile)
    weights = np.where(spread>.078,spread,0.)
    limits = np.r_[frame.ravel()-np.tile([move,move,.28],n),np.zeros(n)]
    ceiling = np.r_[frame.ravel()+np.tile([move,move,.28],n),np.zeros(n)]
    start = np.r_[frame.ravel(),np.zeros(n)]
    multiplier = np.zeros(len(pairs)+4*n)
    penalty = (45.,19.)[profile]
    before_violation = None
    max_alpha = 0.
    best_side = np.inf
    best = None
    for stage,(ratio,extra,tau) in enumerate(((1.,.026,.0018),(.74,.018,.0007),(.50,.012,.00024),
                                              (.28,.007,.000065),(.14,.004,0.),(.062,.0012,0.),
                                              (0.,0.,0.),(0.,0.,0.),(0.,0.,0.),(0.,0.,0.))):
        half_range = (.167 if profile==0 else .21)*ratio*weights
        limits[3*n:] = -half_range
        ceiling[3*n:] = half_range
        box = target+(before-target+extra)*ratio
        bias = direction*.104*ratio*weights*alignment

        def loss(state):
            value,gradient,_ = native.evaluate(state,n,box,pairs,multiplier,penalty,tau)
            error = state[3*n:]-bias
            gain = .11 if stage<3 else .018
            gradient[3*n:] += 2*gain*error
            return value+gain*float(error@error),gradient

        result = minimize(loss,start,jac=True,method='L-BFGS-B',bounds=list(zip(limits,ceiling,strict=True)),
                          options={'maxiter':230 if ratio else 360,'maxls':32,'ftol':6e-17,'gtol':3e-9})
        start = result.x
        _,_,residual = native.evaluate(start,n,box,pairs,multiplier,penalty,tau)
        severity = float(max(0.,residual.max()))
        max_alpha = max(max_alpha,float(np.max(abs(start[3*n:]))))
        multiplier = np.maximum(0.,multiplier+penalty*residual)
        if before_violation is not None and severity>max(before_violation*.74,5e-8):
            penalty = min(penalty*3.1,90000.)
        before_violation = severity
        if not ratio:
            pose = start[:3*n].reshape(n,3)
            safe = open_clearances(pose)
            side = float(max(spans(safe))) if safe is not None else np.inf
            if side<best_side:
                best_side,best = side,safe
    pose = start[:3*n].reshape(n,3)
    pose,(violation,loss) = assess(native,pose,target)
    return (n,index,anchor,direction,profile,max_alpha,violation,loss,best_side,perf_counter()-clock),pose,best


def run(args):
    specs = {int(row['n']):row for row in targets()}
    sizes = set(args.sizes or specs)
    if sizes-specs.keys():
        raise ValueError('Select sizes from the Temp 5 targets')
    known = dict(groups(ROOT/'incumbent.csv'))
    library = args.library.resolve()
    base = {n:Decimal(specs[n]['incumbent_side']) for n in sizes}
    jobs = []
    for n in sorted(sizes):
        before,target = float(base[n]),float(specs[n]['published_side'])
        pose = recenter(np.asarray(known[n],dtype=float),before)
        _,anchors = load_bearing_pairs(pose,args.anchors)
        for pair in anchors:
            for profile in (0,1):
                for sign in (-1,1):
                    jobs.append((n,len(jobs),pose,before,target,pair[:2],sign,profile,library))
    args.output.mkdir(parents=True,exist_ok=False)
    seen = {n:[] for n in sizes}
    checked = []
    winners = {}

    def record(n,index,pose,stage):
        coords = list(decimal_rows(pose))
        checks = evaluate_transports(n,coords)
        checked.append({'n':n,'index':index,'stage':stage,'checks':checks})
        values = [checks[k]['side'] for k in ('decimal','float64_round_trip')]
        if all(values):
            side = max(map(Decimal,values))
            save_candidates(args.output/f'closest_{n}_{index}_{stage}.csv',{n:coords})
            if side<base[n]:
                base[n] = side
                winners[n] = coords
                save_candidates(args.output/'verified_improvements.csv',winners)
                print(f'n={n}: v20 and round trip accept side {side}',flush=True)

    with ProcessPoolExecutor(max_workers=args.workers) as pool, \
            (args.output/'trials.csv').open('x',encoding='utf-8',newline='') as file:
        writer = csv.writer(file,lineterminator='\n')
        writer.writerow(('n','index','anchor','direction','profile','max_log_aspect','violation','loss','side','seconds'))
        pending = [pool.submit(solve,job) for job in jobs]
        for done,future in enumerate(as_completed(pending),1):
            row,pose,safe = future.result()
            writer.writerow(row)
            file.flush()
            seen[row[0]].append((row,pose,safe))
            if done%8==0 or done==len(jobs):
                print(f'Finished {done}/{len(jobs)} area-preserving continuation paths',flush=True)
        pending = []
        for n,alternates in seen.items():
            target = float(specs[n]['published_side'])
            for row,pose,safe in sorted(alternates,key=lambda item:(item[0][8],item[0][6]))[:args.finalists]:
                if safe is not None:
                    record(n,row[1],safe,'unit')
                pending.append(pool.submit(refine,library,(n,'aspect_continuation',row[1]),pose,target,float(base[n])))
        for future in as_completed(pending):
            row,safe,_ = future.result()
            if safe is not None:
                record(row[0],row[2],safe,'refit')
    result = {'starts':len(jobs),'refits':len(pending),'verified':checked,
              'best_side':{n:str(side) for n,side in base.items()}}
    (args.output/'result.json').write_text(json.dumps(result,indent=2)+'\n',encoding='utf-8')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output',type=Path)
    parser.add_argument('--library',type=Path,default=ROOT/'aspect_contacts.dll')
    parser.add_argument('--anchors',type=int,default=2)
    parser.add_argument('--finalists',type=int,default=2)
    parser.add_argument('--workers',type=int,default=3)
    parser.add_argument('--sizes',nargs='+',type=int)
    args = parser.parse_args()
    if min(args.anchors,args.finalists,args.workers)<1:
        parser.error('Positive search budgets are required')
    run(args)
