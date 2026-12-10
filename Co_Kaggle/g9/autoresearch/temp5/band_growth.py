"""Extend interior bands of compact smaller packings toward the Temp 5 targets."""

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import csv
from decimal import Decimal
import json
import math
from pathlib import Path
from time import perf_counter

import numpy as np

from autoresearch.common.geometry import groups, save_candidates
from autoresearch.common.polish import decimal_rows, half_extent, normalize, spans
from autoresearch.temp3.prepare_requested import signature
from autoresearch.temp4.tighten_roundtrip import evaluate_transports
from autoresearch.temp5.setup import ROOT, targets
from autoresearch.temp5.wade_hopper import PUBLIC_LAYOUTS, engine, initialize_worker


def donor_jobs(specs, portfolio, radius, pool_count, family_deficit=None):
    probes = []
    for n,row in specs.items():
        target = float(row['published_side'])-3e-7
        grid = int(target)
        for strips in range(1,6):
            smaller = grid-strips
            core = (n-(grid*grid-smaller**2) if family_deficit is None
                    else smaller**2+smaller-family_deficit)
            probes.append((n,target,strips,core))
    nearby = {m for _,_,_,core in probes for m in range(core-radius,core+radius+1)}
    roots = {n:normalize(np.asarray(rows,dtype=float)) for n,rows in groups(portfolio) if n in nearby}
    sizes = {n:float(max(spans(pose))) for n,pose in roots.items()}
    for n,target,strips,core in probes:
        viable = [m for m in roots if abs(m-core)<=radius and sizes[m]+strips<=target+.065]
        # A surplus of donor squares helps if the cut discards some tilted tiles.
        if family_deficit is None:
            eligible = sorted(viable,key=lambda m:(-m,sizes[m]))[:pool_count]
        else:
            eligible = sorted(viable,key=lambda m:(abs(m-core),sizes[m]))[:pool_count]
        for m in eligible:
            yield n,target,strips,m,roots[m]


def trim(pose, n):
    while len(pose)>n:
        half = half_extent(pose[:,2,None])
        low = pose[:,:2]-half
        high = pose[:,:2]+half
        borders = np.unique(np.r_[low.argmin(axis=0),high.argmax(axis=0)])
        masks = [np.delete(pose,index,axis=0) for index in borders]
        pose = min(masks,key=lambda p:float(max(spans(p))))
    return pose


def run_one(job):
    n,target,k,m,donor,axial,diagonal,keep = job
    timer = perf_counter()
    e = engine()
    import sq_research as r

    before = float(e.side(donor))
    rng = np.random.default_rng(9987*n+174*k+m)
    points = r.band_points(donor,before,step=.30,offsets=(-.62,0.,.62))
    xs,ys = [r.levels(donor,axis,before) for axis in (0,1)]
    points += [(rng.choice(xs),rng.choice(ys)) for _ in range(axial)]
    screened = []
    seeds = []
    seen = set()

    def examine(mode,label,pose):
        length = float(e.side(pose))
        gap = float(e.min_gap_strict(pose))
        screened.append((mode,label,len(pose),length,gap))
        if gap<-6e-10 or length>target+.070:
            return
        if len(pose)<n-3:
            return
        pose = trim(pose,n)
        length = float(e.side(pose))
        token = signature(pose)
        if token not in seen:
            seen.add(token)
            seeds.append((len(pose),length,mode,label,pose))

    for x,y in points:
        pose = r.inflate_at(donor,k,float(x),float(y),tol=-8e-13)
        examine('axial',(float(x),float(y)),pose)
    direction = r.band_dir(donor)
    if direction is not None:
        for mirror in (direction=='rise',direction!='rise'):
            reflected = donor.copy()
            if mirror:
                reflected[:,0] = before-reflected[:,0]
                reflected[:,2] *= -1.
            band = abs(e.fold(reflected[:,2]))>np.deg2rad(3)
            if not np.any(~band):
                continue
            centers = reflected[band,:2]-reflected[band,:2].mean(axis=0)
            projected = centers@np.array([1.,-1.])/math.sqrt(2.)
            for cut in np.linspace(projected.min()+.4,projected.max()-.4,diagonal):
                pose,_ = r.inflate_diag(donor,k,cut,tol=-8e-13,mirror=mirror)
                examine('diagonal',(int(mirror),float(cut)),pose)

    useful = sorted(seeds,key=lambda entry:(entry[1]>target,-entry[0],entry[1]))[:keep]
    return n,m,k,before,screened,useful,perf_counter()-timer


def run(args):
    specs = {int(row['n']):row for row in targets() if int(row['n']) in args.sizes}
    if set(args.sizes)!=specs.keys():
        raise ValueError('Select only pinned Temp 5 targets')
    jobs = [(*offer,args.axial,args.diagonal,args.keep)
            for offer in donor_jobs(specs,args.portfolio,args.radius,args.per_depth,args.family_deficit)]
    args.output.mkdir(parents=True,exist_ok=False)
    stages = {n:[] for n in specs}
    audit = []
    wins = {}
    with ProcessPoolExecutor(max_workers=args.workers,initializer=initialize_worker) as pool, \
            (args.output/'trials.csv').open('x',encoding='utf-8',newline='') as stream:
        writer = csv.writer(stream,lineterminator='\n')
        writer.writerow(('n','donor_n','strips','donor_side','method','cut','count','raw_side','raw_gap'))
        pending = [pool.submit(run_one,job) for job in jobs]
        for i, future in enumerate(as_completed(pending),1):
            n,m,k,before,scanned,found,seconds = future.result()
            writer.writerows((n,m,k,before,*row) for row in scanned)
            stream.flush()
            stages[n].extend((m,k,*candidate) for candidate in found)
            maximum = max((x[2] for x in scanned if x[4]>=-6e-10),default=0)
            print(f'{i}/{len(pending)} n={n}: donor {m}+{k} strips, {len(scanned)} cuts, '
                  f'largest count {maximum} in {seconds:.2f}s',flush=True)

    e = engine()
    for n, candidates in stages.items():
        target = Decimal(specs[n]['published_side'])
        incumbent = Decimal(specs[n]['incumbent_side'])
        used = set()
        best = incumbent
        selected = sorted(candidates,key=lambda x:(x[3]>float(target),-x[2],x[3]))
        for m,k,count,length,method,label,pose in selected:
            if count<n-2:
                continue
            token = signature(pose)
            if token in used:
                continue
            used.add(token)
            pose = e.open_contacts(pose,target=3e-12)
            coords = list(decimal_rows(pose))
            checks = evaluate_transports(count,coords)
            values = [checks[mode]['side'] for mode in ('decimal','float64_round_trip')]
            official = max(map(Decimal,values)) if all(values) else None
            audit.append(dict(n=n,donor=m,strips=k,count=count,method=method,cut=label,checks=checks))
            if official is not None:
                filename = f'closest_{n}_{m}_{k}.csv' if count==n else f'partial_{n}_{m}_{k}.csv'
                path = args.output/filename
                if not path.exists():
                    save_candidates(path,{count:coords})
                if count==n and official<best:
                    best = official
                    wins[n] = coords
                    save_candidates(args.output/'verified_improvements.csv',wins)
                    print(f'n={n}: v20 accepted {official} from donor {m}',flush=True)
            if len(used)>=args.finalists:
                break
    (args.output/'result.json').write_text(json.dumps(dict(donors=len(jobs),verified=audit),indent=2)+'\n',
                                           encoding='utf-8')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output',type=Path)
    parser.add_argument('--portfolio',type=Path,default=PUBLIC_LAYOUTS)
    parser.add_argument('--sizes',nargs='+',type=int,default=[456,738,794])
    parser.add_argument('--workers',type=int,default=3)
    parser.add_argument('--radius',type=int,default=10)
    parser.add_argument('--family-deficit',type=int,
                        help='Use donor sizes k*k+k minus this deficit for integer part k')
    parser.add_argument('--per-depth',type=int,default=2)
    parser.add_argument('--axial',type=int,default=128)
    parser.add_argument('--diagonal',type=int,default=24)
    parser.add_argument('--keep',type=int,default=3)
    parser.add_argument('--finalists',type=int,default=4)
    args = parser.parse_args()
    if min(args.workers,args.radius,args.per_depth,args.axial,args.diagonal,args.keep,args.finalists)<1:
        parser.error('Positive search budgets are required')
    run(args)
