"""Choose both donor seams jointly after reducing their placement conflict graph."""

import argparse
from collections import Counter, deque
from concurrent.futures import ProcessPoolExecutor, as_completed
import csv
from decimal import Decimal
from itertools import product
import json
from pathlib import Path
from time import perf_counter

import numpy as np
from scipy.spatial import cKDTree

from local_patch import MARGIN, collides
from autoresearch.common.geometry import save_candidates
from autoresearch.common.polish import decimal_rows, half_extent, normalize
from autoresearch.temp2.packing_sat import select
from autoresearch.temp2.search_gpu import Pressure
from autoresearch.temp4.tighten_roundtrip import evaluate_transports
from autoresearch.temp5.refit import assess, float_side, refine
from autoresearch.temp5.setup import ROOT, reference, targets


DILATION = 1.+8e-9
WALL_GAP = 2e-8


def reduce_graph(count, edges, witness=()):
    # A vertex of degree one can replace its neighbor. A vertex whose closed
    # neighborhood contains that of an adjacent vertex can be discarded.
    links = [set() for _ in range(count)]
    for i,j in edges:
        links[i].add(j)
        links[j].add(i)
    active = np.ones(count,dtype=bool)
    selected = np.zeros(count,dtype=bool)
    selected[list(witness)] = True
    forced = []
    pending = deque(range(count))

    def remove(i):
        active[i] = False
        selected[i] = False
        for j in sorted(links[i]):
            links[j].remove(i)
            pending.append(j)
        links[i].clear()

    while pending:
        i = pending.popleft()
        if not active[i]:
            continue
        if len(links[i])<=1:
            forced.append(i)
            if links[i]:
                remove(next(iter(links[i])))
            remove(i)
            continue
        for j in sorted(links[i]):
            if links[i]-{j} <= links[j]:
                selected[i] |= selected[j]
                remove(j)

    remaining = np.flatnonzero(active)
    ids = {int(j):i for i,j in enumerate(remaining)}
    pairs = [(ids[i],ids[j]) for i in remaining for j in sorted(links[i]) if j>i]
    return (np.asarray(forced,dtype=int), remaining, np.asarray(pairs,dtype=int).reshape(-1,2),
            np.flatnonzero(selected[remaining]))


def placement_layers(donor, box, shifts):
    pose = normalize(donor)
    pose[:,:2] = pose[:,:2]*DILATION + WALL_GAP
    half = half_extent(pose[:,2,None])
    if shifts is None:
        shifts = np.maximum(0.,(pose[:,:2]+half).max(axis=0)-box+WALL_GAP)
    choices = []
    for x,y in product(*[(0,shift) for shift in shifts]):
        copy = pose.copy()
        copy[:,:2] -= [x,y]
        inside = ((copy[:,:2]-half>=WALL_GAP*.7)&(copy[:,:2]+half<=box-WALL_GAP*.7)).all(axis=1)
        choices.append(copy[inside])
    all_sites = np.vstack(choices)
    _,index,inverse = np.unique(np.round(all_sites,9),axis=0,return_index=True,return_inverse=True)
    order = np.argsort(index)
    inverse = np.argsort(order)[inverse]
    groups = np.split(inverse,np.cumsum([len(choice) for choice in choices[:-1]]))
    return all_sites[index[order]],groups,shifts


def solve(job, seeded=False):
    n,m,tag,box,source,shifts,slack,seconds = job
    start = perf_counter()
    sites,_,shifts = placement_layers(source,box,shifts)
    pairs = cKDTree(sites[:,:2]).query_pairs(1.415,output_type='ndarray')
    i,j = pairs.T
    pairs = pairs[collides(sites[i],sites[j],margin=MARGIN-slack)]
    witness = []
    if seeded:
        from autoresearch.temp5.seam_exchange import expand

        _,pose = expand(job,5,6)
        distance,witness = cKDTree(sites).query(pose)
        if np.max(distance)>1e-8:
            raise RuntimeError('The matching witness contains a site outside the joint model')
    forced,remaining,edges,preferred = reduce_graph(len(sites),pairs,witness)
    counts = len(sites),len(pairs),len(forced),len(remaining),len(preferred)+len(forced)
    rest = sites[remaining]
    goal = max(0,n-len(forced))
    solution = None
    if not goal:
        solution,status,upper = sites[forced[:n]],'forced',len(forced)+len(remaining)
    elif len(rest)<goal:
        status,upper = 'reduction_bound',len(forced)+len(remaining)
    else:
        edge_i,edge_j = edges.T
        partial,status,bound,*_ = select(rest,rest[preferred],edge_i,edge_j,goal,seconds)
        upper = len(forced)+bound
        if partial is not None:
            solution = np.vstack((sites[forced],partial))
        elif tag!='soft' and goal>0 and status!='timeout' and upper>=n-1:
            partial,_,_,*_ = select(rest,rest[preferred],edge_i,edge_j,goal-1,min(seconds,2.0))
            if partial is not None:
                status = 'one_short'
                solution = np.vstack((sites[forced],partial))
    result_size = 0 if solution is None else len(solution)
    row = n,m,tag,box,*shifts,slack,*counts,upper,status,result_size,perf_counter()-start
    return row,solution


def retest(jobs, log, limit):
    with log.open(encoding='ascii',newline='') as file:
        timeouts = [row for row in csv.DictReader(file) if row['status']=='timeout']
    cases = {(job[0],job[1],job[2]):job for job in jobs}
    sizes = Counter()
    for row in sorted(timeouts,key=lambda row:(int(row['cover_upper_bound'])-int(row['n']),
                                               int(row['remaining']))):
        n,m,tag = int(row['n']),int(row['donor']),row['mode']
        group = n,tag=='soft'
        if sizes[group]<limit and (n,m,tag) in cases:
            sizes[group] += 1
            yield cases[n,m,tag]


def prepare(source, limit, seconds):
    _,_,layouts = reference()
    for spec in targets():
        n,target = int(spec['n']),float(spec['published_side'])
        with (source/f'trials_{n}.csv').open(encoding='ascii',newline='') as file:
            rows = list(csv.DictReader(file))
        strict = sorted((r for r in rows if float(r['box'])<target),
                        key=lambda r:(-int(r['count']),float(r['side'])))
        warm = sorted((r for r in rows if float(r['box'])>target),
                      key=lambda r:(-int(r['count']),float(r['side'])))
        strict_by_donor = {int(row['donor']):row for row in strict}
        donors = list(dict.fromkeys([*(int(row['donor']) for row in strict[:limit]),
                                    *(int(row['donor']) for row in warm[:limit//2])]))
        for m in donors:
            donor = np.asarray(layouts[m],dtype=float)
            row = strict_by_donor[m]
            shifts = [float(row['first_shift']),float(row['second_shift'])]
            if row['first_axis']=='1':
                shifts.reverse()
            for tag,box,move,slack in (('matched',target-5e-7,shifts,0.),
                                       ('walls',target-5e-7,None,0.),
                                       ('soft',target+.004,None,.011)):
                yield n,m,tag,box,donor,move,slack,seconds


def run(args):
    jobs = list(prepare(args.source,args.donors,args.seconds))
    if args.retest:
        jobs = list(retest(jobs,args.retest,args.retest_limit))
    args.output.mkdir(parents=True,exist_ok=False)
    (args.output/'partials').mkdir()
    specs = {int(row['n']):row for row in targets()}
    sides = {n:Decimal(row['incumbent_side']) for n,row in specs.items()}
    library = args.library.resolve()
    native = Pressure(library)
    statuses = Counter()
    finalists = []
    verified = []
    winners = {}

    def record(n,label,pose,violation=None):
        coords = list(decimal_rows(pose))
        checks = evaluate_transports(n,coords)
        verified.append({'n':n,'source':label,'checks':checks,'violation':violation})
        values = [checks[k]['side'] for k in ('decimal','float64_round_trip')]
        if all(values):
            length = max(map(Decimal,values))
            save_candidates(args.output/f'closest_{n}_{label}.csv',{n:coords})
            if length < sides[n]:
                sides[n] = length
                winners[n] = coords
                save_candidates(args.output/'verified_improvements.csv',winners)
                print(f'n={n}: v20 and round trip accept side {length}',flush=True)

    with ProcessPoolExecutor(max_workers=args.workers) as pool, \
            (args.output/'trials.csv').open('x',encoding='utf-8',newline='') as file:
        writer = csv.writer(file,lineterminator='\n')
        writer.writerow(('n','donor','mode','box','dx','dy','overlap_slack','sites','edges','forced',
                         'remaining','witness_count','cover_upper_bound','status','count','seconds'))
        pending = [pool.submit(solve,job,bool(args.retest)) for job in jobs]
        for done,future in enumerate(as_completed(pending),1):
            row,pose = future.result()
            n,m,tag = row[:3]
            statuses[row[13]] += 1
            writer.writerow(row)
            file.flush()
            if pose is not None:
                path = args.output/'partials'/f'n{n}_from{m}_{tag}.csv'
                if len(pose)<n:
                    save_candidates(path,{len(pose):list(decimal_rows(pose))})
                else:
                    target = float(specs[n]['published_side'])
                    if tag=='soft':
                        pose = native.repair(pose,target,460)
                    else:
                        record(n,f'{m}_{tag}_raw',pose)
                    pose,(violation,loss) = assess(native,pose,target)
                    best,_ = float_side(pose)
                    finalists.append((n,m,tag,violation,loss,best,pose))
            if done%12==0 or done==len(jobs):
                print(f'Finished {done}/{len(jobs)} joint seam solves',flush=True)

        submitted = []
        for n,spec in specs.items():
            candidates = sorted((item for item in finalists if item[0]==n),key=lambda x:(x[5],x[3],x[4]))
            for index,(_,m,tag,_,_,_,pose) in enumerate(candidates[:args.refits]):
                label = (n,f'{m}_{tag}',index)
                submitted.append(pool.submit(refine,library,label,pose,float(spec['published_side']),
                                             float(spec['incumbent_side'])))
        for job in as_completed(submitted):
            row,safe,_ = job.result()
            n,label,index,violation,*_ = row
            if safe is None:
                continue
            record(n,f'{label}_{index}',safe,violation)
    summary = {'cases':len(jobs),'statuses':dict(statuses),'full_starts':len(finalists),
               'verified_refits':verified,'best_side':{n:str(side) for n,side in sides.items()}}
    (args.output/'result.json').write_text(json.dumps(summary,indent=2)+'\n',encoding='utf-8')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output',type=Path)
    parser.add_argument('--source',type=Path,default=ROOT/'band_seams')
    parser.add_argument('--library',type=Path,default=Path('autoresearch/temp1/pressure.dll'))
    parser.add_argument('--workers',type=int,default=3)
    parser.add_argument('--donors',type=int,default=6)
    parser.add_argument('--refits',type=int,default=4)
    parser.add_argument('--seconds',type=float,default=3.)
    parser.add_argument('--retest',type=Path)
    parser.add_argument('--retest-limit',type=int,default=2)
    args = parser.parse_args()
    if min(args.workers,args.donors,args.refits,args.seconds,args.retest_limit)<=0:
        parser.error('Positive search budgets are required')
    run(args)
