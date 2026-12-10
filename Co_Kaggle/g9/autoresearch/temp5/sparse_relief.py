"""Use a sparse square-size adjustment to seed contact changes in full layouts."""

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import csv
from decimal import Decimal
import json
from pathlib import Path
from time import perf_counter
import warnings

import numpy as np
from scipy.optimize import OptimizeWarning, linprog
from scipy.sparse import coo_matrix

from autoresearch.common.geometry import groups, save_candidates
from autoresearch.common.polish import decimal_rows, half_extent, pair_geometry
from autoresearch.temp2.search_gpu import recenter
from autoresearch.temp4.tighten_roundtrip import evaluate_transports
from autoresearch.temp5.coupled_ejections import quality
from autoresearch.temp5.grow_insertions import MixedPressure
from autoresearch.temp5.refit import float_side, refine
from autoresearch.temp5.setup import ROOT, targets


CLEARANCE = 9e-9


class SizeRelief:
    def __init__(self, base, box, trust):
        self.base = base
        self.n = n = len(base)
        i,j,_,_,ax,ay,dot,relative,_ = pair_geometry(base,np.sqrt(2)+2*trust+1e-6)
        extent = half_extent(base[:,2])
        other = half_extent(relative)
        rhs = []
        rows,cols,data = [],[],[]

        def append(values, indexes, coefficients):
            start = sum(map(len,rhs))
            line = np.arange(start,start+len(values))
            rhs.append(values)
            for index,coefficient in zip(indexes,coefficients,strict=True):
                rows.append(line)
                cols.append(index)
                data.append(np.broadcast_to(coefficient,line.shape))

        ids = np.arange(len(i))
        pick = np.argmax(abs(dot),axis=1)
        projection = dot[ids,pick]
        direction = np.where(projection>=0,1.,-1.)
        x,y = ax[ids,pick]*direction,ay[ids,pick]*direction
        ri,rj = np.where(pick<2,.5,other),np.where(pick<2,other,.5)
        append(abs(projection)-ri-rj-CLEARANCE,(i,j,n+i,n+j,2*n+i,2*n+j),(x,-x,y,-y,-ri,-rj))
        tile = np.arange(n)
        for axis in (0,1):
            pos = axis*n+tile
            coordinate = base[:,axis]
            append(coordinate-extent-CLEARANCE,(pos,2*n+tile),(-1.,-extent))
            append(box-coordinate-extent-CLEARANCE,(pos,2*n+tile),(1.,-extent))
            for sign in (-1.,1.):
                append(np.zeros(n),(pos,3*n+pos),(sign,-1.))
        self.b = np.concatenate(rhs)
        self.matrix = coo_matrix((np.concatenate(data),(np.concatenate(rows),np.concatenate(cols))),
                                 shape=(len(self.b),5*n)).tocsc()
        self.matrix.eliminate_zeros()
        self.bounds = [(-trust,trust)]*(2*n)+[(0.,.37)]*n+[(0.,trust)]*(2*n)

    def solve(self, weights):
        n = self.n
        cost = np.r_[np.zeros(2*n),weights,np.full(2*n,.002)]
        with warnings.catch_warnings():
            warnings.filterwarnings('ignore',category=OptimizeWarning,message='Unrecognized options.*')
            solution = linprog(cost,A_ub=self.matrix,b_ub=self.b,bounds=self.bounds,method='highs-ds',
                               options={'threads':1,'time_limit':4.,'primal_feasibility_tolerance':1e-9})
        if not solution.success:
            return None
        pose = self.base.copy()
        pose[:,:2] += solution.x[:2*n].reshape(2,n).T
        return pose,solution.x[2*n:3*n]


def costs(pose, box, mode, rng):
    wall = np.minimum(pose[:,:2],box-pose[:,:2]).min(axis=1)-half_extent(pose[:,2])
    tilt = np.abs(pose[:,2])
    profiles = (np.ones(len(pose)),1.+2.*np.exp(-2.*np.maximum(0.,wall)),
                1.+2.*np.exp(-12.*tilt),.58+1.6*tilt)
    if mode<len(profiles):
        return profiles[mode]
    theta = rng.uniform(-np.pi,np.pi)
    direction = np.array([np.cos(theta),np.sin(theta)])
    return .95+.44*np.cos((pose[:,:2]@direction)*(1.2+.22*(mode%4))+rng.uniform(-np.pi,np.pi))


def control(library):
    tile = np.array([[.5,.51,0.],[1.5,.51,0.],[2.5,.51,0.]])
    native = MixedPressure(library)
    pose,shrink = SizeRelief(recenter(tile,2.96),2.96,.14).solve(np.ones(3))
    np.testing.assert_allclose(shrink.sum(),.04,atol=8e-8,rtol=0.)
    _,_,error = native.mixed_objective(pose.ravel(),1.-shrink,2.96)
    assert error<3e-8,error


def fit(job):
    n,index,mode,pose,target,library = job
    clock = perf_counter()
    rng = np.random.default_rng(1087*n+index*7187)
    native = MixedPressure(library)
    state = SizeRelief(pose,target,.14)
    weights = costs(pose,target,mode,rng)
    solution = state.solve(weights)
    if solution is None:
        return (n,index,mode,0,0.,0.,None,None,None,float('inf'),perf_counter()-clock),None,None
    initial,shrink = solution
    # Reweight the LP to concentrate the size changes onto fewer contacts.
    sparse = state.solve(weights/(shrink+.012)**.65)
    if sparse is not None:
        initial,shrink = sparse
    chosen = np.flatnonzero(shrink>3e-8)
    if not len(chosen):
        return (n,index,mode,0,0.,0.,0.,0.,quality(native,initial,target)[0],
                float_side(initial)[0],perf_counter()-clock),initial,initial
    order = np.r_[np.setdiff1d(np.arange(n),chosen),chosen]
    initial = initial[order]
    sizes = 1.-shrink[chosen]
    _,_,exact = native.mixed_objective(initial.ravel(),sizes,target)
    initial_side = sizes.min()
    distances = np.linalg.norm(initial[:,None,:2]-initial[-len(chosen):][None,:,:2],axis=2).min(axis=1)
    neighborhood = distances<2.1
    if len(chosen)<=60:
        scaled = np.maximum(.60,1.-shrink[chosen]*(5.+mode%3))
        bend = ((.032+.026*(mode//4))*np.exp(-distances[neighborhood]/1.3))
        initial[neighborhood,2] += bend*rng.uniform(-1.,1.,int(neighborhood.sum()))
        initial[neighborhood,:2] += (.72*bend[:,None])*rng.normal(size=(int(neighborhood.sum()),2))
        for softness in (1.,.72,.42,.23,.09,0.):
            trial_sizes = 1.-(1.-scaled)*softness
            initial = native.settle(initial,trial_sizes,target,160)
    else:
        initial = native.repair(initial,target,520)
    worst,_ = quality(native,initial,target)
    side,closed = float_side(initial)
    return (n,index,mode,len(chosen),float(shrink.sum()),float(initial_side),exact,
            int(neighborhood.sum()),worst,side,perf_counter()-clock),initial,closed


def run(args):
    native = args.library.resolve()
    control(native)
    base = dict(groups(ROOT/'incumbent.csv'))
    specs = {int(row['n']):row for row in targets()}
    wanted = set(args.sizes or specs)
    if wanted-specs.keys():
        raise ValueError('Select sizes from the Temp 5 targets')
    goals = {n:float(specs[n]['published_side'])-3e-7 for n in wanted}
    best = {n:Decimal(specs[n]['incumbent_side']) for n in wanted}
    jobs = []
    for n in sorted(wanted):
        seed = np.asarray(base[n],dtype=float)
        for mode in range(args.modes):
            jobs.append((n,len(jobs),mode,recenter(seed,goals[n]),goals[n],native))
    args.output.mkdir(parents=True,exist_ok=False)
    candidates = {n:[] for n in wanted}
    checked = []
    wins = {}

    def verify(n,index,pose,stage):
        coords = list(decimal_rows(pose))
        checks = evaluate_transports(n,coords)
        values = [checks[k]['side'] for k in ('decimal','float64_round_trip')]
        checked.append(dict(n=n,index=index,stage=stage,checks=checks))
        if all(values):
            length = max(map(Decimal,values))
            save_candidates(args.output/f'closest_{n}_{index}_{stage}.csv',{n:coords})
            if length<best[n]:
                best[n] = length
                wins[n] = coords
                save_candidates(args.output/'verified_improvements.csv',wins)
                print(f'n={n}: v20 accepted {length}',flush=True)

    with ProcessPoolExecutor(max_workers=args.workers) as pool, \
            (args.output/'trials.csv').open('x',encoding='utf-8',newline='') as stream:
        writer = csv.writer(stream,lineterminator='\n')
        writer.writerow(('n','index','profile','shrunk_count','total_shrink','smallest_side','mixed_worst',
                         'nearby_count','unit_worst','side_after_dilation','seconds'))
        futures = [pool.submit(fit,job) for job in jobs]
        for done, future in enumerate(as_completed(futures),1):
            row,pose,closed = future.result()
            n,index = row[:2]
            writer.writerow(row)
            stream.flush()
            if pose is not None:
                candidates[n].append((row,pose))
                if closed is not None and row[-2]<=float(best[n])+.0002:
                    verify(n,index,closed,'unit')
            if done%8==0 or done==len(jobs):
                print(f'Finished {done}/{len(jobs)} sparse relief paths',flush=True)
        pressure = args.pressure.resolve()
        pending = []
        for n,batch in candidates.items():
            for row,pose in sorted(batch,key=lambda x:(x[0][-2],x[0][-3]))[:args.finalists]:
                record = n,'sparse_relief',row[1]
                pending.append(pool.submit(refine,pressure,record,pose,goals[n],float(best[n])))
        for future in as_completed(pending):
            row,closed,_ = future.result()
            if closed is not None:
                verify(row[0],row[2],closed,'refit')
    result = dict(starts=len(jobs),refits=len(pending),verified=checked,best_side={n:str(v) for n,v in best.items()})
    (args.output/'result.json').write_text(json.dumps(result,indent=2)+'\n',encoding='utf-8')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output',type=Path)
    parser.add_argument('--library',type=Path,default=ROOT/'grow_energy.dll')
    parser.add_argument('--pressure',type=Path,default=Path('autoresearch/temp1/pressure.dll'))
    parser.add_argument('--workers',type=int,default=3)
    parser.add_argument('--modes',type=int,default=6)
    parser.add_argument('--finalists',type=int,default=2)
    parser.add_argument('--sizes',type=int,nargs='+')
    args = parser.parse_args()
    if min(args.workers,args.modes,args.finalists)<1:
        parser.error('Positive search budgets are required')
    run(args)
