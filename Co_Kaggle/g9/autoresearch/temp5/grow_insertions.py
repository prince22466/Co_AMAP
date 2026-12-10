"""Insert a smaller square and grow it while the existing packing rearranges."""

import argparse
from collections import Counter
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
from autoresearch.common.polish import CLEARANCE, decimal_rows, half_extent
from autoresearch.temp2.search_gpu import Pressure, recenter
from autoresearch.temp4.tighten_roundtrip import evaluate_transports
from autoresearch.temp5.refit import assess, float_side, load_bank, refine
from autoresearch.temp5.setup import ROOT, targets


class MixedPressure(Pressure):
    def __init__(self, path):
        super().__init__(path)
        self.mixed = self.library.mixed_energy
        self.mixed.argtypes = [self.pointer, ctypes.c_int, ctypes.c_int, self.pointer,
                               ctypes.c_double, ctypes.c_double, self.pointer, self.pointer]
        self.mixed.restype = ctypes.c_double

    def mixed_objective(self, flat, sizes, box):
        gradient = np.empty_like(flat)
        worst = ctypes.c_double()
        n = len(flat)//3
        energy = self.mixed(flat.ctypes.data_as(self.pointer), n, n-len(sizes),
                            sizes.ctypes.data_as(self.pointer), box, CLEARANCE,
                            gradient.ctypes.data_as(self.pointer), ctypes.byref(worst))
        return energy, gradient, worst.value

    def settle(self, pose, sizes, box, iterations):
        def loss(flat):
            return self.mixed_objective(flat, sizes, box)[:2]

        result = minimize(loss, pose.ravel(), method='L-BFGS-B', jac=True,
                          options={'gtol': 1e-10, 'ftol': 1e-16, 'maxiter': iterations, 'maxls': 30})
        return result.x.reshape(-1, 3)


def objective_control(native):
    flat = np.array([.6,.65,.11, 1.33,.81,-.13, .93,1.33,.22, 1.62,1.52,-.32])
    units = native.objective(flat,4,2.)
    mixed = native.mixed_objective(flat,np.ones(2),2.)
    for ordinary, partial in zip(units,mixed,strict=True):
        np.testing.assert_allclose(ordinary,partial,atol=1e-15,rtol=0.)
    scales = np.array([.63,.88])
    _,analytic,_ = native.mixed_objective(flat,scales,2.)
    probes = np.eye(len(flat))*1e-6
    central = [(native.mixed_objective(flat+p,scales,2.)[0]
                - native.mixed_objective(flat-p,scales,2.)[0])/2e-6 for p in probes]
    np.testing.assert_allclose(analytic,central,atol=1e-8,rtol=0.)


def cavities(pose, box, count, spacing=.94):
    # Rank candidate centers by the largest square that can enter with its neighbors fixed.
    grid = np.linspace(.13,box-.13,int(box/.13)+1)
    x,y = np.meshgrid(grid,grid)
    xy = np.column_stack((x.ravel(),y.ravel()))
    neighbors = pose[cKDTree(pose[:,:2]).query(xy,k=12)[1]]
    dx,dy = np.moveaxis(xy[:,None,:]-neighbors[:,:,:2],-1,0)
    observed = neighbors[:,:,2]
    c,s = np.cos(observed),np.sin(observed)
    support_axis = np.maximum(abs(c*dx+s*dy),abs(-s*dx+c*dy))
    wall = np.minimum(xy,box-xy).min(axis=1)
    angles = np.deg2rad(np.arange(-40.,41.,8.))
    values = np.zeros(len(xy))
    rotations = np.zeros(len(xy))
    for angle in angles:
        c,s = np.cos(angle),np.sin(angle)
        own_axis = np.maximum(abs(c*dx+s*dy),abs(-s*dx+c*dy))
        extent = half_extent(observed-angle)
        capacity = np.maximum(2*(own_axis-extent),(support_axis-.5)/extent).min(axis=1)
        capacity = np.minimum(capacity,wall/half_extent(angle))
        better = capacity>values
        values[better],rotations[better] = capacity[better],angle
    chosen = []
    for index in np.argsort(-values,kind='stable'):
        if values[index]<.16:
            break
        if all(np.linalg.norm(xy[index]-xy[prior])>spacing for prior in chosen):
            chosen.append(index)
            yield values[index],np.r_[xy[index],rotations[index]]
        if len(chosen)==count:
            break


def grow(job):
    n,label,index,mode,cap,tile,base,box,library = job
    clock = perf_counter()
    native = MixedPressure(library)
    if mode=='facilitated':
        helpers = np.argsort(np.linalg.norm(base[:,:2]-tile[:2],axis=1))[:2]
        order = np.r_[np.delete(np.arange(len(base)),helpers),helpers]
        pose = np.vstack((base[order],tile))
    else:
        pose = np.vstack((base,tile))
    initial = min(.83,max(.14,cap-.003))
    initial_residual = native.mixed_objective(pose.ravel(),np.array([initial]),box)[2]
    if mode=='direct':
        pose = native.repair(pose,box,940)
    else:
        for progress in np.linspace(0.,1.,13):
            sizes = [initial+(1-initial)*progress]
            if mode=='facilitated':
                shrink = .12*np.sin(np.pi*progress)**2
                sizes = [1-shrink,1-.75*shrink,*sizes]
            pose = native.settle(pose,np.asarray(sizes),box,85 if progress<1 else 280)
        pose = native.repair(pose,box,660)
    aligned,(violation,loss) = assess(native,pose,box)
    side,_ = float_side(aligned)
    wall = min(*tile[:2],*(box-tile[:2]))
    row = n,label,index,mode,cap,wall,initial_residual,violation,loss,side,perf_counter()-clock
    return row,aligned


def run(args):
    specs = {int(row['n']):row for row in targets()}
    chosen = set(args.sizes or specs)
    if chosen-specs.keys():
        raise ValueError('Select sizes from the Temp 5 targets')
    library = args.library.resolve()
    native = MixedPressure(library)
    objective_control(native)
    originals = dict(groups(ROOT/'predecessors.csv'))
    jobs = []
    for n in specs.keys() & chosen:
        box = float(specs[n]['published_side'])
        seeds = [('preceding_incumbent',np.asarray(originals[n-1],dtype=float))]
        seeds += [(label,pose) for label,pose in load_bank(n,ROOT/'bank') if len(pose)==n-1]
        kept = 0
        witnesses = set()
        for label,donor in seeds:
            side,safe = float_side(donor)
            if side>=box-4e-7:
                continue
            donor = recenter(safe,box)
            signature = tuple(sorted(map(tuple,np.round(donor,2))))
            if signature in witnesses:
                continue
            witnesses.add(signature)
            for index,(cap,tile) in enumerate(cavities(donor,box,args.centers)):
                for mode in ('direct','growth','facilitated'):
                    jobs.append((n,label,index,mode,cap,tile,donor,box,library))
            kept += 1
            if kept==args.donors:
                break
    args.output.mkdir(parents=True,exist_ok=False)
    estimates = {n:[] for n in sorted(chosen)}
    with ProcessPoolExecutor(max_workers=args.workers) as pool, \
            (args.output/'trials.csv').open('x',encoding='utf-8',newline='') as file:
        writer = csv.writer(file,lineterminator='\n')
        writer.writerow(('n','donor','site','schedule','capacity','wall_distance','initial_violation',
                         'violation','loss','side_estimate','seconds'))
        pending = [pool.submit(grow,job) for job in jobs]
        for i,future in enumerate(as_completed(pending),1):
            row,pose = future.result()
            estimates[row[0]].append((row,pose))
            writer.writerow(row)
            file.flush()
            if i%12==0 or i==len(jobs):
                print(f'Finished {i}/{len(jobs)} insertion schedules',flush=True)

        finalists = []
        for n,results in estimates.items():
            if not results:
                continue
            best_per_mode = {}
            for row,pose in sorted(results,key=lambda result:(result[0][9],result[0][7],result[0][8])):
                best_per_mode.setdefault(row[3],(row,pose))
            box = float(specs[n]['published_side'])
            incumbent = float(specs[n]['incumbent_side'])
            for row,pose in best_per_mode.values():
                label = f'{row[1]}_{row[3]}'
                finalists.append(pool.submit(refine,library,(n,label,row[2]),pose,box,incumbent))

        winner = {}
        best = {n:Decimal(specs[n]['incumbent_side']) for n in chosen}
        attempts = []
        for job in as_completed(finalists):
            refit,safe,_ = job.result()
            n,label,index,violation,loss,side,iterations = refit
            row = dict(n=n,source=label,site=index,violation=violation,loss=loss,
                       side_estimate=side if np.isfinite(side) else None,lp_trials=iterations)
            if safe is not None:
                coords = list(decimal_rows(safe))
                checks = evaluate_transports(n,coords)
                row['checks'] = checks
                values = [checks[k]['side'] for k in ('decimal','float64_round_trip')]
                if all(values):
                    accepted = max(map(Decimal,values))
                    save_candidates(args.output/f'closest_{n}_{label}.csv',{n:coords})
                    if accepted < best[n]:
                        best[n] = accepted
                        winner[n] = coords
                        save_candidates(args.output/'verified_improvements.csv',winner)
                        print(f'n={n}: v20 and round trip accept side {accepted}',flush=True)
            attempts.append(row)
    counts = Counter(job[3] for job in jobs)
    summary = {'trials':len(jobs),'schedules':dict(counts),'refits':attempts,
               'best_side':{n:str(side) for n,side in best.items()}}
    (args.output/'result.json').write_text(json.dumps(summary,indent=2)+'\n',encoding='utf-8')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output',type=Path)
    parser.add_argument('--library',type=Path,default=ROOT/'grow_energy.dll')
    parser.add_argument('--sizes',nargs='+',type=int)
    parser.add_argument('--workers',type=int,default=4)
    parser.add_argument('--donors',type=int,default=2)
    parser.add_argument('--centers',type=int,default=6)
    args = parser.parse_args()
    if min(args.workers,args.donors,args.centers)<1:
        parser.error('Positive search budgets are required')
    run(args)
