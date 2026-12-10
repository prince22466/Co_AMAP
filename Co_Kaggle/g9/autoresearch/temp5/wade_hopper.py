"""Test Ross Wade's force-guided hopper on the unsolved Temp 5 packings."""

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import csv
from decimal import Decimal
from functools import cache
import json
from pathlib import Path
import sys
from time import perf_counter

import numpy as np

from autoresearch.common.geometry import groups, save_candidates
from autoresearch.common.polish import decimal_rows, normalize, spans
from autoresearch.temp2.search_gpu import recenter
from autoresearch.temp4.tighten_roundtrip import evaluate_transports
from autoresearch.temp5.band_alignment import match
from autoresearch.temp5.setup import ROOT, targets


ENGINE_DIRECTORY = ROOT.parent/'temp1/public/refresh/rosswade'
PUBLIC_LAYOUTS = ROOT/'public_refresh/hopper_latest.csv'
RECORD_MARGIN = .006


@cache
def engine():
    sys.path.insert(0,str(ENGINE_DIRECTORY.resolve()))
    import sq_engine

    return sq_engine


def enable_one_solver_thread(e):
    base = e.new_solver

    def new_solver():
        solver = base()
        solver.setOptionValue('threads',1)
        return solver

    e.new_solver = new_solver


def broad_type(e):
    class BroadHopper(e.Hopper):
        """Use Wade's local fit and LP quench with a larger movable cluster."""

        def trial(self):
            rng, current, length, compactor = self.rng,self.P,self.S,self.C
            broad = rng.random()<.5
            self.stats['trials'] += 1
            self.stats['broad'] = self.stats.get('broad',0)+int(broad)
            anchor = rng.choice(len(current),p=self.w/self.w.sum())
            center = current[anchor,:2]+rng.normal(0,.4,2)
            radius = rng.uniform(1.7,3.8) if broad else rng.uniform(1.,2.3)
            distance = np.linalg.norm(current[:,:2]-center,axis=1)
            cluster = np.flatnonzero((distance<radius)&self.loose)
            if not 0<len(cluster)<=(18 if broad else 9):
                return False
            # Keep two rings beyond the changed tiles so the local fit sees their contacts.
            near = np.flatnonzero(distance<radius+1.5)
            ring = np.flatnonzero((distance>=radius+1.5)&(distance<radius+3.9))
            subset = np.r_[near,ring]
            free = np.zeros(len(subset),dtype=bool)
            free[:len(near)] = self.loose[near] | (distance[near]<radius)
            proposal = current.copy()
            opened = rng.random()<.6
            if opened:
                eta = rng.uniform(.03,.16 if broad else .12)
                axis = int(rng.integers(2))
                across = self.cen[compactor.body,axis]>center[axis]+rng.uniform(-1.,1.)
                proposal[across,axis] += eta
                if e.min_gap_over(proposal,compactor.near)<-1e-9:
                    return False
            for tile in cluster:
                proposal[tile,:2] += rng.normal(0,.12 if rng.random()<.5 else .3,2)
                turn = rng.random()
                if .35<=turn<.60:
                    proposal[tile,2] = rng.choice(self.palette)
                elif .60<=turn<.80:
                    proposal[tile,2] += rng.normal(0,.05)
                elif turn>=.80:
                    proposal[tile,2] = rng.uniform(-.78,.78)
            started = perf_counter()
            fitted,error = e.relax(proposal[subset],free,length+(eta if opened else 0.)+1e-9,250,1e-16)
            if error<=1e-14 and opened:
                proposal[near] = fitted[:len(near)]
                proposal[across,axis] -= eta
                fitted,error = e.relax(proposal[subset],free,length+1e-9,250,1e-16)
            self.clock['relax'] += perf_counter()-started
            if error>1e-14:
                return False
            proposal[near] = fitted[:len(near)]
            change = np.max(abs(proposal[near]-current[near]),axis=1)
            if change.max()<1e-3:
                return False
            proposal[near[change<=1e-9]] = current[near[change<=1e-9]]
            self.stats['fit'] += 1
            started = perf_counter()
            prediction = self.L.evaluate(proposal,near[change>1e-9])
            self.clock['local_lp'] += perf_counter()-started
            if prediction is None or prediction>length-2e-8:
                return False
            self.stats['promising'] += 1
            started = perf_counter()
            compactor.basis = dict(self.warm)
            shortened,new_length,residual = compactor.compact(proposal,max_iter=60,patience=1)
            self.clock['compact'] += perf_counter()-started
            if residual>2e-9 or new_length>length-1e-8:
                if not np.array_equal(compactor.anchor,current[:,:2]):
                    compactor.build(current,np.flatnonzero(self.loose))
                compactor.P = current
                return False
            self.stats['wins'] += 1
            self.reset(shortened)
            return True

    return BroadHopper


def initialize_worker():
    enable_one_solver_thread(engine())


def width(pose):
    return float(max(spans(pose)))


def loaded_removals(e, donor, count, limit):
    force = e.Hopper(donor,seed=0)
    loads = force.L.loads()
    tilt = abs(e.fold(donor[:,2]))
    extent = (abs(np.cos(donor[:,2]))+abs(np.sin(donor[:,2])))/2
    boundary = np.minimum(donor[:,:2]-extent[:,None],force.S-donor[:,:2]-extent[:,None]).min(axis=1)
    degree = np.bincount(e.neighbour_pairs(donor,1.14).ravel(),minlength=len(donor))
    ids = np.argsort(-loads,kind='stable')
    near_wall = np.argsort(boundary,kind='stable')
    non_grid = np.argsort(-tilt,kind='stable')
    low_degree = np.argsort(degree,kind='stable')
    selected = []
    for row in zip(ids,near_wall,non_grid,low_degree,strict=True):
        for tile in row:
            if tile not in selected and all(np.linalg.norm(donor[tile,:2]-donor[j,:2])>.65 for j in selected):
                selected.append(int(tile))
                if len(selected)==limit:
                    break
        if len(selected)==limit:
            break
    if count==1:
        return [(index,) for index in selected]
    return [tuple(np.argsort(np.linalg.norm(donor[:,:2]-donor[i,:2],axis=1),kind='stable')[:count])
            for i in selected]


def delete_and_compact(job):
    n, name, donor, before, limit, retain = job
    e = engine()
    clock = perf_counter()
    results = []
    all_trials = []
    for removed in loaded_removals(e,donor,len(donor)-n,limit):
        reduced = np.ascontiguousarray(np.delete(donor,removed,axis=0))
        fit = e.Compactor(reduced,r=.027)
        closed, length, _ = fit.compact(max_iter=24,patience=2)
        measured = float(e.side(closed))
        gap = float(e.min_gap_strict(closed))
        all_trials.append([list(map(int,removed)),measured,gap,fit.nsolve])
        if np.isfinite(measured) and gap>-2e-8 and measured<before+.09:
            label = f'{name}_remove_'+'_'.join(map(str,removed))
            results.append((label,closed))
    results.sort(key=lambda item:width(item[1]))
    return n,name,all_trials,results[:retain],perf_counter()-clock


def hop(job):
    n, name, candidate, seed, mode, seconds, before = job
    e = engine()
    time0 = perf_counter()
    chooser = broad_type(e) if mode=='wide' else e.Hopper
    h = chooser(candidate,seed=seed)
    initial = float(e.side(h.P))
    had_force = h.applicable()
    pose,_ = h.run(seconds)
    final = float(e.side(pose))
    raw_gap = float(e.min_gap_strict(pose))
    if h.stats['wins'] and final<before+RECORD_MARGIN and raw_gap>-2e-8:
        pose = e.open_contacts(pose,target=3e-12)
    return (n,name,seed,mode,initial,final,raw_gap,had_force,h.stats,h.clock,perf_counter()-time0),pose


def read_pool(selected, portfolios, limit):
    specs = {int(r['n']):r for r in targets() if int(r['n']) in selected}
    incumbent = {n:normalize(np.asarray(rows,dtype=float)) for n,rows in groups(ROOT/'incumbent.csv') if n in selected}
    banks = {n:[] for n in selected}
    neighbors = {}
    audit = json.loads((ROOT/'audit/verifications.json').read_bytes())
    for row in audit:
        n = row['n']
        if n not in selected or not row['decimal']['side'] or not row['roundtrip']['side']:
            continue
        length = max(float(row[mode]['side']) for mode in ('decimal','roundtrip'))
        if length>float(specs[n]['incumbent_side'])+.09:
            continue
        path = Path(row['source'])
        pose = next((np.asarray(coords,dtype=float) for i,coords in groups(path) if i==n),None)
        if pose is not None:
            banks[n].append((f'{path.parent.name}/{path.stem}',normalize(pose)))
    for path in portfolios:
        for count,rows in groups(path):
            if count in selected:
                banks[count].append((path.stem,normalize(np.asarray(rows,dtype=float))))
            elif any(count-n in (1,2) for n in selected):
                pose = normalize(np.asarray(rows,dtype=float))
                best = neighbors.get(count)
                if best is None or width(pose)<width(best[1])-1e-8:
                    neighbors[count] = (f'{path.stem}_{count}',pose)
    picked = {}
    for n,batch in banks.items():
        before = float(specs[n]['incumbent_side'])
        picked[n] = [('incumbent',incumbent[n])] if limit else []
        for label,pose in sorted(batch,key=lambda entry:width(entry[1])):
            if len(picked[n])>=limit or width(pose)>before+.09:
                break
            shifted = recenter(pose,before)
            report = [match(shifted,recenter(old,before),before) for _,old in picked[n]]
            if all(line[0]>.0025 and (line[6]==0 or line[5]/line[6]<.92) for line in report):
                picked[n].append((label,pose))
    return specs,picked,neighbors


def run(args):
    wanted = set(args.sizes)
    if args.seed_files:
        specs = {int(row['n']):row for row in targets() if int(row['n']) in wanted}
        picked = {n:[] for n in wanted}
        for path in args.seed_files:
            for n,rows in groups(path):
                if n in wanted:
                    picked[n].append((f'{path.parent.name}/{path.stem}',normalize(np.asarray(rows,dtype=float))))
        if any(not entries for entries in picked.values()):
            raise ValueError('Provide a full explicit start for each selected size')
        neighbors = {}
    else:
        specs,picked,neighbors = read_pool(wanted,args.portfolios,args.layouts)
    best = {n:Decimal(row['incumbent_side']) for n,row in specs.items()}
    won = {}
    checks = []
    removals = []
    args.output.mkdir(parents=True,exist_ok=False)
    seed_id = 0

    def submit(pool,n,label,pose,mode):
        nonlocal seed_id
        seed_id += 1
        return pool.submit(hop,(n,label,pose,args.seed+seed_id,mode,args.seconds,float(best[n])))

    with ProcessPoolExecutor(max_workers=args.workers,initializer=initialize_worker) as pool, \
            (args.output/'trials.csv').open('x',encoding='utf-8',newline='') as stream:
        writer = csv.writer(stream,lineterminator='\n')
        writer.writerow(('n','source','seed','mode','start_side','end_side','raw_gap','loads_present',
                         'stats','timings','seconds'))
        if args.removals:
            removed = [pool.submit(delete_and_compact,(n,label,donor,float(best[n]),args.removals,args.keep_deletions))
                       for n in sorted(wanted) for count,(label,donor) in neighbors.items()
                       if count-n in args.offsets and width(donor)<float(best[n])+.24]
        else:
            removed = []
        futures = []
        for n,batch in picked.items():
            for label,pose in batch:
                for mode in args.modes:
                    futures.append(submit(pool,n,label,pose,mode))
        for future in as_completed(removed):
            n,label,scans,alternates,seconds = future.result()
            removals.append(dict(n=n,source=label,scans=scans,kept=[name for name,_ in alternates],seconds=seconds))
            print(f'n={n}: screened {len(scans)} deletions from {label}, kept {len(alternates)}',flush=True)
            for source,pose in alternates:
                for _ in range(args.deletion_repeats):
                    futures.append(submit(pool,n,source,pose,'wide'))
        (args.output/'deletions.json').write_text(json.dumps(removals,indent=2)+'\n',encoding='utf-8')
        for i, future in enumerate(as_completed(futures),1):
            row,pose = future.result()
            n,label,seed,mode,start,end,_,has_load,stats,*_ = row
            writer.writerow(row)
            stream.flush()
            print(f'{i}/{len(futures)} n={n} {mode} {label}: {start:.9f} to {end:.9f} '
                  f"in {stats['trials']} moves, {stats['wins']} wins, loads {has_load}",flush=True)
            if not (end<float(best[n])+RECORD_MARGIN and end<start-1e-9):
                continue
            coords = list(decimal_rows(pose))
            verified = evaluate_transports(n,coords)
            values = [verified[k]['side'] for k in ('decimal','float64_round_trip')]
            checks.append(dict(n=n,seed=seed,source=label,checks=verified))
            if all(values):
                length = max(map(Decimal,values))
                save_candidates(args.output/f'closest_{n}_{seed}.csv',{n:coords})
                if length<best[n]:
                    best[n] = length
                    won[n] = coords
                    save_candidates(args.output/'verified_improvements.csv',won)
                    print(f'n={n}: v20 accepted {length}, target {specs[n]["published_side"]}',flush=True)
    report = dict(runs=len(futures),deletion_groups=len(removals),checked=checks,
                  best_side={n:str(side) for n,side in best.items()})
    (args.output/'result.json').write_text(json.dumps(report,indent=2)+'\n',encoding='utf-8')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output',type=Path)
    parser.add_argument('--sizes',nargs='+',type=int,default=[456,738,794])
    parser.add_argument('--portfolios',nargs='+',type=Path,default=[PUBLIC_LAYOUTS])
    parser.add_argument('--seed-files',nargs='+',type=Path)
    parser.add_argument('--layouts',type=int,default=2)
    parser.add_argument('--seconds',type=int,default=35)
    parser.add_argument('--modes',nargs='+',choices=('plain','wide'),default=['plain','wide'])
    parser.add_argument('--removals',type=int,default=12)
    parser.add_argument('--keep-deletions',type=int,default=2)
    parser.add_argument('--offsets',nargs='+',choices=(1,2),type=int,default=[1,2])
    parser.add_argument('--deletion-repeats',type=int,default=1)
    parser.add_argument('--workers',type=int,default=3)
    parser.add_argument('--seed',type=int,default=201267)
    args = parser.parse_args()
    if (set(args.sizes)-{int(row['n']) for row in targets()}
            or min(args.workers,args.seconds,args.keep_deletions,args.deletion_repeats)<1
            or args.removals<0 or args.layouts<0 or not(args.layouts or args.removals or args.seed_files)):
        parser.error('Use pinned target sizes and positive search budgets')
    run(args)
