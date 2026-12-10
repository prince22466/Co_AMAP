"""Fit nearly compatible three-for-two replacements with continuous motion."""

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import csv
from decimal import Decimal
import json
from pathlib import Path
from time import perf_counter

import numpy as np
from scipy.optimize import minimize
from scipy.spatial import cKDTree

from autoresearch.common.geometry import groups, save_candidates
from autoresearch.common.polish import decimal_rows, linear_step, pair_geometry, spans
from autoresearch.temp2.search_gpu import Pressure, recenter
from autoresearch.temp4.tighten_roundtrip import evaluate_transports
from autoresearch.temp5.contact_ejections import ContactEvents, controls, key, sampling_angles
from autoresearch.temp5.grow_insertions import MixedPressure
from autoresearch.temp5.refit import float_side, refine
from autoresearch.temp5.seam_refill import load
from autoresearch.temp5.setup import ROOT, targets


def scan(job):
    n, name, pose, box, library, step, limit, slack, alternates = job
    scanner = ContactEvents(library)
    states = [pose]
    if alternates:
        moves, winner, counts, kind = scanner.choices(pose,box,sampling_angles(pose,step,0),alternates)
        if winner is not None:
            return (n,name,box,1,1,counts.tolist()), [(0.,(-1,-1),kind,winner)]
        for blocker,*candidate in moves:
            result = pose.copy()
            result[int(blocker)] = candidate
            states.append(result)
    seeds = []
    events = np.zeros(7,dtype=np.uint64)
    visited = set()
    for i, state in enumerate(states):
        suggestions,winner,stats,kind = scanner.near_replacements(
            state,box,sampling_angles(state,step,i),limit,slack
        )
        events += stats
        if winner is not None:
            return (n,name,box,i+1,len(seeds)+1,events.tolist()), [(0.,(-1,-1),kind,winner),*seeds]
        for first,second,estimate,*poses in suggestions:
            blockers = int(first),int(second)
            trio = np.array(poses).reshape(3,3)
            _,_,_,_,_,_,dot,_,support = pair_geometry(trio,1.42)
            measured = max(0.,np.max(support-np.max(abs(dot),axis=1),initial=0.))
            if abs(measured-estimate)>1e-8:
                raise ValueError(f'Three-square overlap mismatch at {n}: {measured} vs {estimate}')
            token = blockers,key(trio)
            if token in visited:
                continue
            visited.add(token)
            seeds.append((measured,blockers,'relaxed',np.vstack((np.delete(state,blockers,axis=0),trio))))
    return (n,name,box,len(states),len(seeds),events.tolist()), sorted(seeds,key=lambda entry:entry[0])[:limit]


def quality(native, pose, box):
    loss,_,worst = native.objective(pose.ravel(),len(pose),box)
    return worst,loss


def linear_fit(native, pose, box, movable, rounds, rng=None, angles=True):
    best = quality(native,pose,box)
    for i in range(rounds):
        fraction = i/max(1,rounds-1)
        angle_trust = .053*(.09**fraction) if angles else 0.
        center_trust = .14*(.12**fraction)
        # A fixed ring contains all possible contacts while the moving group changes.
        distance = cKDTree(pose[movable,:2]).query(pose[:,:2],p=np.inf)[0]
        local = distance<1.42+2*center_trust
        delta = linear_step(pose[local],angle_trust,rng if i%3==2 else None,
                            position_trust=center_trust,release_upright=True,fixed_side=box,
                            movable=movable[local],time_limit=.65)
        if delta is None:
            continue
        change = np.zeros_like(pose)
        change[local] = delta
        for step in (1.,.55,.25):
            trial = pose+step*change
            key = quality(native,trial,box)
            if key<best:
                pose,best = trial,key
                break
        if best[0]<7e-9:
            break
    return pose,best


def settle(native, pose, box, movable, scales, iterations):
    def loss(vector):
        stage = pose.copy()
        stage[movable] = vector.reshape(-1,3)
        energy,grad,_ = native.mixed_objective(stage.ravel(),scales,box)
        return energy,grad.reshape(-1,3)[movable].ravel()

    start = pose[movable]
    width = np.tile([.40,.40,.26],len(start))
    center = start.ravel()
    attempt = minimize(loss,center,jac=True,method='L-BFGS-B',bounds=list(zip(center-width,center+width,strict=True)),
                       options={'maxiter':iterations,'maxls':22,'ftol':3e-15,'gtol':3e-9})
    result = pose.copy()
    result[movable] = attempt.x.reshape(-1,3)
    return result


def fit(job):
    n, name, index, box, target, gap, blockers, kind, initial, library, levels = job
    clock = perf_counter()
    native = MixedPressure(library)
    initial_error = quality(native,initial,box)[0]
    pose = initial
    fit_steps = []
    if kind!='relaxed':
        length = float(max(spans(pose)))
        return (n,name,index,box,blockers,gap,initial_error,[],initial_error,length,0.), pose, pose

    distance = np.linalg.norm(initial[:,None,:2]-initial[-3:][None,:,:2],axis=2).min(axis=1)
    order = np.argsort(distance,kind='stable')
    movable = np.zeros(n,dtype=bool)
    movable[-3:] = True
    rng = np.random.default_rng(413*n+index)

    pose,measured = linear_fit(native,pose,box,movable,4,angles=False)
    fit_steps.append((3,'fixed_angles',measured[0]))
    start_size = max(.66,1.-initial_error*1.04)
    for rank, count in enumerate(levels):
        movable[order[:count]] = True
        if measured[0]<7e-9:
            break
        # Preserve the best unit-square geometry while exploring a grow-back path.
        from_small = initial if rank==0 else pose
        least_scale = start_size if rank==0 else max(.79,1.-1.1*measured[0])
        for scale in np.linspace(least_scale,1.,7)[1:]:
            from_small = settle(native,from_small,box,movable,np.full(3,scale),75)
        stepped = min((pose,from_small),key=lambda p:quality(native,p,box))
        pose,measured = linear_fit(native,stepped,box,movable,9,rng)
        fit_steps.append((int(movable.sum()),'released_neighbors',measured[0]))
    by_side, safe = float_side(pose)
    # Full-layout refits downstream start from the best exact residual at the target.
    final_worst = quality(native,pose,target)[0]
    return ((n,name,index,box,blockers,gap,initial_error,fit_steps,final_worst,by_side,perf_counter()-clock),
            pose,safe)


def controls_for_fit(pressure):
    base = np.array([[x,y,0.] for y in (1.506,2.508) for x in (.501,1.505,2.509)])
    additions = np.array([[.509,.502,0.],[1.505,.502,.006],[2.501,.502,0.]])
    start = np.vstack((base,additions))
    active = np.arange(len(start))>=len(base)
    native = Pressure(pressure)
    before,_ = quality(native,start,3.012)
    closed,after = linear_fit(native,start,3.012,active,5)
    assert before>.005 and after[0]<7e-9 and np.array_equal(closed[~active],base), (before,after)
    verification = evaluate_transports(len(closed),list(decimal_rows(closed)))
    assert all(verification[k]['side'] and float(verification[k]['side'])<=3.012
               for k in ('decimal','float64_round_trip')), verification


def run(args):
    native = args.events.resolve()
    pressure = args.pressure.resolve()
    library = args.mixed.resolve()
    controls(native)
    controls_for_fit(pressure)
    specs = {int(row['n']):row for row in targets()}
    chosen = set(args.sizes or specs)
    if chosen-specs.keys():
        raise ValueError('Select sizes from the Temp 5 targets')
    original = dict(groups(ROOT/'predecessors.csv'))
    best = {n:Decimal(specs[n]['incumbent_side']) for n in chosen}
    goals = {n:Decimal(specs[n]['published_side']) for n in chosen}
    started = []
    for n in sorted(chosen):
        _,_,fault = next(load(ROOT/'fault_chain'/f'seeds_{n}.txt'))
        sources = [('predecessor',np.array(original[n-1],dtype=float)),('fault_chain',fault)]
        for slack in args.slacks:
            used = set()
            box = float(goals[n])+slack-3e-7
            for label, seed in sources:
                if max(spans(seed))+1e-8>=box:
                    continue
                pose = np.ascontiguousarray(recenter(seed,box))
                signature = key(pose)
                if signature not in used:
                    used.add(signature)
                    started.append((n,label,pose,box,native,args.step,args.seeds,args.overlap,args.alternates))

    args.output.mkdir(parents=True,exist_ok=False)
    summary = []
    verified = []
    candidates = {n:[] for n in chosen}
    wins = {}

    def verify(n,index,pose,stage):
        coords = list(decimal_rows(pose))
        checks = evaluate_transports(n,coords)
        valid = [checks[k]['side'] for k in ('decimal','float64_round_trip')]
        verified.append(dict(n=n,index=index,stage=stage,checks=checks))
        if all(valid):
            length = max(map(Decimal,valid))
            save_candidates(args.output/f'closest_{n}_{index}_{stage}.csv',{n:coords})
            if length<best[n]:
                best[n] = length
                wins[n] = coords
                save_candidates(args.output/'verified_improvements.csv',wins)
                print(f'n={n}: v20 accepted {length}, target {goals[n]}',flush=True)

    with ProcessPoolExecutor(max_workers=args.workers) as pool, \
            (args.output/'trials.csv').open('x',encoding='utf-8',newline='') as stream:
        writer = csv.writer(stream,lineterminator='\n')
        writer.writerow(('n','source','index','box','blockers','sampled_overlap','initial_worst','fit_steps',
                         'target_worst','side_after_dilation','seconds'))
        scans = [pool.submit(scan,job) for job in started]
        fits = []
        for finished in as_completed(scans):
            row, proposals = finished.result()
            n,label,box,*_ = row
            summary.append(row)
            print(f'n={n} {label} {box:.9f}: {len(proposals)} coupled starts',flush=True)
            for gap,blockers,kind,pose in proposals:
                job = n,label,len(fits),box,float(goals[n]),gap,blockers,kind,pose,library,args.levels
                fits.append(pool.submit(fit,job))
        (args.output/'seeds.json').write_text(json.dumps(summary,indent=2)+'\n',encoding='utf-8')
        for i, finished in enumerate(as_completed(fits),1):
            row,pose,safe = finished.result()
            n,_,index = row[:3]
            writer.writerow(row)
            stream.flush()
            candidates[n].append((row,pose))
            if safe is not None and row[-2]<=float(best[n])+.0002:
                verify(n,index,safe,'local')
            if i%12==0 or i==len(fits):
                print(f'Finished {i}/{len(fits)} coupled contact fits',flush=True)

        pending = []
        for n, starts in candidates.items():
            ranked = sorted(starts,key=lambda x:(x[0][-2],x[0][-3]))
            by_residual = sorted(starts,key=lambda x:x[0][-3])
            wanted = dict((item[0][2],item) for item in ranked[:args.finalists]+by_residual[:args.finalists])
            for row,pose in wanted.values():
                pending.append(pool.submit(refine,pressure,row[:3],pose,float(goals[n]),float(best[n])))
            if wanted:
                np.savez_compressed(args.output/f'finalists_{n}.npz',
                                    indices=np.array(list(wanted)),
                                    poses=np.stack([pose for _,pose in wanted.values()]))
        for finished in as_completed(pending):
            row,safe,_ = finished.result()
            if safe is not None:
                verify(row[0],row[2],safe,'refit')
    result = dict(start_boxes=len(started),coupled_fits=len(fits),full_refits=len(pending),verified=verified,
                  best_side={n:str(side) for n,side in best.items()})
    (args.output/'result.json').write_text(json.dumps(result,indent=2)+'\n',encoding='utf-8')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output',type=Path)
    parser.add_argument('--events',type=Path,default=ROOT/'contact_ejections.dll')
    parser.add_argument('--pressure',type=Path,default=Path('autoresearch/temp1/pressure.dll'))
    parser.add_argument('--mixed',type=Path,default=ROOT/'grow_energy.dll')
    parser.add_argument('--sizes',nargs='+',type=int)
    parser.add_argument('--workers',type=int,default=4)
    parser.add_argument('--step',type=float,default=2.5)
    parser.add_argument('--seeds',type=int,default=5)
    parser.add_argument('--alternates',type=int,default=2)
    parser.add_argument('--overlap',type=float,default=.39)
    parser.add_argument('--slacks',type=float,nargs='+',default=[0.,.022])
    parser.add_argument('--levels',type=int,nargs='+',default=[12,28,58])
    parser.add_argument('--finalists',type=int,default=2)
    args = parser.parse_args()
    if min(args.workers,args.seeds,args.step,args.overlap,args.finalists,*args.levels)<=0 or args.overlap>=1.:
        parser.error('Search budgets must be positive and overlap must be below one unit')
    run(args)
