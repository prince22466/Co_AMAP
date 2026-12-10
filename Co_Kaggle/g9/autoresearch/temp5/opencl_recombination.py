"""Screen recombined band geometries on OpenCL, then certify on the CPU."""

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import csv
from decimal import Decimal
import json
from pathlib import Path
from time import perf_counter

import numpy as np
from scipy.optimize import linear_sum_assignment
from scipy.spatial.distance import cdist

from opencl_search import accelerator, evolve
from autoresearch.common.geometry import groups, save_candidates
from autoresearch.common.polish import decimal_rows, normalize
from autoresearch.temp2.insertion_relax import insertions
from autoresearch.temp2.search_gpu import Pressure, recenter
from autoresearch.temp3.prepare_requested import signature
from autoresearch.temp4.tighten_roundtrip import evaluate_transports
from autoresearch.temp5.refit import assess, float_side, load_bank, refine
from autoresearch.temp5.setup import ROOT, targets


def alignment(pose, base):
    # Keep tile labels stable for geometric crossover. The assignment is only a relabeling.
    pose = normalize(pose)
    _, indexes = linear_sum_assignment(cdist(base[:,:2],pose[:,:2],metric='sqeuclidean'))
    return pose[indexes]


def initial_bank(n, base, box, rows, goal):
    selected = [('incumbent',base)]
    found = {signature(base)}
    for label,pose in rows:
        if len(pose)==n:
            options = [pose] if len(selected)<9 else []
        elif len(pose)==n-1:
            options = [p for _,p in insertions(recenter(pose,goal),goal,3,spacing=.75)] if len(selected)<20 else []
        else:
            continue
        for item in options:
            key = signature(item)
            if key not in found:
                selected.append((label,alignment(item,base)))
                found.add(key)
        if len(selected)>=20:
            break
    return [(label,recenter(pose,box)) for label,pose in selected]


def crossover(a, b, rng):
    tilted = np.flatnonzero(abs(a[:,2])>.08)
    pivot = a[rng.choice(tilted) if len(tilted) else rng.integers(len(a)),:2]
    heading = rng.uniform(0,np.pi)
    direction = np.array([np.cos(heading),np.sin(heading)])
    proj = (a[:,:2]-pivot) @ direction
    blend = (1 + np.tanh(proj/rng.uniform(.7,1.8)))/2
    pose = a.copy()
    pose[:,:2] += blend[:,None]*(b[:,:2]-a[:,:2])
    delta = (b[:,2]-a[:,2]+np.pi/4) % (np.pi/2)-np.pi/4
    pose[:,2] += blend*delta
    return pose


def bend(pose, rng):
    changed = pose.copy()
    eligible = np.flatnonzero(abs(pose[:,2])>.10)
    if not len(eligible):
        eligible = np.arange(len(pose))
    first = pose[rng.choice(eligible)]
    closest = np.linalg.norm(pose[eligible,:2]-first[:2],axis=1)
    far = eligible[closest>3.5]
    second = pose[rng.choice(far)] if len(far) else first
    turn = rng.uniform(.03,.16) * rng.choice((-1,1))
    amplitude = rng.uniform(.12,.48)
    for center,sign in ((first,1.),(second,-1.)):
        axis = np.array([np.cos(center[2]),np.sin(center[2])])
        normal = axis[::-1]*[-1,1]
        delta = pose[:,:2]-center[:2]
        u,v = delta@axis,delta@normal
        footprint = np.exp(-.5*((u/rng.uniform(1.7,4.0))**2+(v/rng.uniform(.8,2.1))**2))
        rotation = sign*turn*footprint
        cs,sn=np.cos(rotation),np.sin(rotation)
        x,y=delta.T
        changed[:,:2] += np.column_stack((cs*x-sn*y-x,sn*x+cs*y-y))
        changed[:,:2] += sign*amplitude*footprint[:,None]*axis
        changed[:,2] += rotation
    return changed


def niche(pose, box):
    # Retain families with different tilted footprints even when their energies differ.
    tilted = pose[abs(pose[:,2])>.09]
    bins = np.clip(np.floor(6*tilted[:,:2]/box).astype(int),0,5)
    counters = np.bincount(6*bins[:,0]+bins[:,1],minlength=36)
    return tuple(counters//4)


def screen(args, runtime, native, row, writer, file):
    n = int(row['n'])
    target,before = float(row['published_side']),float(row['incumbent_side'])
    rng = np.random.default_rng(args.seed+n)
    base = recenter(np.asarray(dict(groups(ROOT/'incumbent.csv'))[n],dtype=float),target)
    initial = initial_bank(n,base,before+.015,list(load_bank(n,ROOT/'bank')),target)
    population = [(label,pose) for label,pose in initial]
    survivors = []
    step_id = 0
    start = perf_counter()
    for epoch in range(args.epochs):
        box = (before+.012, target+.010, target)[epoch%3]
        proposals, labels = [], []
        for i in range(args.chains):
            if i<len(initial) and (epoch%3==0 or i<4):
                lab, pose = initial[i]
                labels.append(lab)
                proposals.append(recenter(pose,box))
                continue
            label, parent = population[rng.integers(len(population))]
            pose = parent
            if i%3==0:
                _,alternate = initial[rng.integers(len(initial))]
                pose = crossover(parent,alternate,rng)
                label = 'splice_'+label.removeprefix('splice_').removeprefix('bend_')
            else:
                pose = bend(parent,rng)
                label = 'bend_'+label.removeprefix('bend_').removeprefix('splice_')
            labels.append(label)
            proposals.append(recenter(pose,box))
        elapsed_start = perf_counter()
        returned = evolve(runtime,np.asarray(proposals),box,args.scale)
        elapsed = perf_counter()-elapsed_start
        evolved = []
        for label,pose in zip(labels,returned,strict=True):
            aligned,(violation,loss) = assess(native,pose,target)
            estimated,_ = float_side(aligned)
            quality = (loss,violation,estimated,step_id)
            evolved.append((quality,label,aligned))
            writer.writerow((n,epoch,step_id,label,box,loss,violation,estimated,elapsed))
            step_id += 1
        file.flush()
        families = {}
        for record in sorted((*survivors,*evolved),key=lambda r:r[0]):
            key = niche(record[2],target)
            families.setdefault(key,record)
        survivors = list(families.values())[:max(24,args.finalists*3)]
        population = [(label,pose) for _,label,pose in survivors[:18]] + initial
    first = sorted(survivors,key=lambda r:r[0][1])[:max(1,args.finalists//2)]
    first.extend(sorted(survivors,key=lambda r:r[0][2]))
    used = set()
    ordered = []
    for quality,label,pose in first:
        if quality[-1] in used:
            continue
        used.add(quality[-1])
        ordered.append(((n,label,quality[-1],None,None,quality[1],quality[0],quality[2]),pose,target,before))
        if len(ordered)==args.finalists:
            break
    print(f'n={n}: {step_id} GPU starts, {len(survivors)} retained shapes, {perf_counter()-start:.1f} s',flush=True)
    return ordered


def run(args):
    args.output.mkdir(parents=True,exist_ok=False)
    runtime = accelerator(kernel_source=(ROOT.parent/'common/cpp/opencl_pressure.cl').read_text(encoding='ascii'))
    library = args.library.resolve()
    native = Pressure(library)
    all_specs = {int(row['n']):row for row in targets()}
    chosen = {n:row for n,row in all_specs.items() if not args.sizes or n in args.sizes}
    if not chosen or set(args.sizes or chosen)-set(chosen):
        raise ValueError('The selected sizes must be Temp 5 targets')
    finalists = []
    with (args.output/'screen.csv').open('x',encoding='utf-8',newline='') as file:
        writer = csv.writer(file,lineterminator='\n')
        writer.writerow(('n','epoch','start','source','screen_side','loss_at_target','violation_at_target',
                         'estimated_legal_side','batch_seconds'))
        for row in chosen.values():
            finalists.extend(screen(args,runtime,native,row,writer,file))
    for n in chosen:
        local = [(record,pose) for record,pose,_,_ in finalists if record[0]==n]
        np.savez_compressed(args.output/f'finalists_{n}.npz',ids=[r[2] for r,_ in local],poses=[p for _,p in local])

    sides = {n:Decimal(row['incumbent_side']) for n,row in chosen.items()}
    nearest = {}
    winners = {}
    with ProcessPoolExecutor(max_workers=args.workers) as pool, \
            (args.output/'refits.csv').open('x',encoding='utf-8',newline='') as file:
        writer = csv.writer(file,lineterminator='\n')
        writer.writerow(('n','seed','index','violation','loss','side_estimate','lp_trials'))
        pending = [pool.submit(refine,library,*job) for job in finalists]
        for done,future in enumerate(as_completed(pending),1):
            row,pose,_ = future.result()
            n = row[0]
            writer.writerow(row)
            file.flush()
            if pose is not None and (n not in nearest or row[5]<nearest[n][0]):
                nearest[n] = row[5],pose
            if pose is not None and row[5]<float(sides[n])-1e-8:
                coords = list(decimal_rows(pose))
                checks = evaluate_transports(n,coords)
                values = [checks[k]['side'] for k in ('decimal','float64_round_trip')]
                if all(values) and max(map(Decimal,values))<sides[n]:
                    sides[n] = max(map(Decimal,values))
                    winners[n] = coords
                    save_candidates(args.output/'verified_improvements.csv',winners)
                    print(f'n={n}: v20 and round trip accept side {sides[n]}',flush=True)
            if done%5==0 or done==len(finalists):
                print(f'Finished {done}/{len(finalists)} CPU refits',flush=True)
    closest = {}
    for n,(_,pose) in nearest.items():
        coords = list(decimal_rows(pose))
        save_candidates(args.output/f'closest_{n}.csv',{n:coords})
        closest[n] = evaluate_transports(n,coords)
    summary = {'device':runtime[-1].name,'starts':len(chosen)*args.chains*args.epochs,
               'refits':len(finalists),'verified_closest':closest,
               'best_side':{n:str(side) for n,side in sides.items()}}
    (args.output/'result.json').write_text(json.dumps(summary,indent=2)+'\n',encoding='utf-8')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output',type=Path)
    parser.add_argument('--library',type=Path,default=Path('autoresearch/temp1/pressure.dll'))
    parser.add_argument('--chains',type=int,default=48)
    parser.add_argument('--epochs',type=int,default=15)
    parser.add_argument('--finalists',type=int,default=6)
    parser.add_argument('--workers',type=int,default=3)
    parser.add_argument('--scale',type=float,default=.65)
    parser.add_argument('--seed',type=int,default=367584)
    parser.add_argument('--sizes',type=int,nargs='*')
    args = parser.parse_args()
    if min(args.chains,args.epochs,args.finalists,args.workers,args.scale)<1e-9:
        parser.error('Positive search budgets are required')
    run(args)
