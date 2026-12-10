"""Revisit all four offset layers using exact bipartite exchanges."""

import argparse
from collections import deque
from concurrent.futures import ProcessPoolExecutor, as_completed
import csv
from decimal import Decimal
import json
from pathlib import Path
from time import perf_counter

import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import maximum_bipartite_matching
from scipy.spatial import cKDTree

from local_patch import MARGIN, collides
from autoresearch.common.geometry import save_candidates
from autoresearch.common.polish import decimal_rows, spans
from autoresearch.temp4.tighten_roundtrip import evaluate_transports
from autoresearch.temp5.joint_seams import placement_layers, prepare
from autoresearch.temp5.refit import refine
from autoresearch.temp5.setup import targets


def maximal_independent(left,right,edges,matched,inverse):
    reached_left = matched<0
    reached_right = np.zeros(len(right),dtype=bool)
    pending = deque(np.flatnonzero(reached_left))
    while pending:
        i = pending.popleft()
        for j in edges.indices[edges.indptr[i]:edges.indptr[i+1]]:
            if reached_right[j]:
                continue
            reached_right[j] = True
            mate = inverse[j]
            if mate>=0 and not reached_left[mate]:
                reached_left[mate] = True
                pending.append(mate)
    return np.r_[left[reached_left],right[~reached_right]]


def exchange(graph,state,layer):
    both = np.intersect1d(state,layer,assume_unique=True)
    left = np.setdiff1d(state,both,assume_unique=True)
    right = np.setdiff1d(layer,both,assume_unique=True)
    pairs = graph[left][:,right]
    matched = maximum_bipartite_matching(pairs,perm_type='column')
    inverse = np.full(len(right),-1,dtype=int)
    inverse[matched[matched>=0]] = np.flatnonzero(matched>=0)
    for selected in (maximal_independent(left,right,pairs,matched,inverse),
                     maximal_independent(right,left,pairs.T.tocsr(),inverse,matched)):
        expected = len(left)+len(right)-np.count_nonzero(matched>=0)
        if len(selected)!=expected:
            raise RuntimeError('Exchange count disagrees with the bipartite optimum')
        yield np.sort(np.r_[selected,both])


def expand(job, limit, rounds):
    n,m,tag,box,source,shifts,slack,_ = job
    clock = perf_counter()
    sites,layers,_ = placement_layers(source,box,shifts)
    i,j = cKDTree(sites[:,:2]).query_pairs(1.415,output_type='ndarray').T
    keep = collides(sites[i],sites[j],margin=MARGIN-slack)
    i,j = i[keep],j[keep]
    graph = coo_matrix((np.ones(2*len(i),dtype=bool),(np.r_[i,j],np.r_[j,i])),
                       shape=(len(sites),len(sites))).tocsr()
    layers = [np.unique(layer) for layer in layers if len(layer)]
    previous = layers
    plans = 0
    best = max(previous,key=len)
    for step in range(rounds):
        candidates = {}
        for state in previous:
            for layer in layers:
                plans += 1
                for chosen in exchange(graph,state,layer):
                    candidates.setdefault(chosen.tobytes(),chosen)
        ranked = sorted(candidates.values(),key=lambda value:(-len(value),max(spans(sites[value]))))
        if len(ranked[0])>=len(best):
            best = ranked[0]
        if len(best)>=n:
            break
        selected = ranked[:limit]
        if {value.tobytes() for value in selected}=={value.tobytes() for value in previous}:
            break
        previous = selected
    packed = sites[best[:n]]
    if graph[best][:,best].nnz:
        raise RuntimeError('A returned layout contains conflicting sites')
    row = n,m,tag,box,len(sites),plans,step+1,len(best),max(spans(packed)),perf_counter()-clock
    return row,packed


def run(args):
    jobs = list(prepare(args.source,args.donors,1.))
    args.output.mkdir(parents=True,exist_ok=False)
    specs = {int(row['n']):row for row in targets()}
    best = {n:Decimal(row['incumbent_side']) for n,row in specs.items()}
    winning = {}
    checks = []
    library = args.library.resolve()

    def record(n,label,pose):
        rows = list(decimal_rows(pose))
        result = evaluate_transports(n,rows)
        checks.append({'n':n,'source':label,'checks':result})
        exact = [result[k]['side'] for k in ('decimal','float64_round_trip')]
        if all(exact):
            value = max(map(Decimal,exact))
            save_candidates(args.output/f'closest_{n}_{label}.csv',{n:rows})
            if value<best[n]:
                best[n] = value
                winning[n] = rows
                save_candidates(args.output/'verified_improvements.csv',winning)
                print(f'n={n}: v20 and round trip accept side {value}',flush=True)

    with ProcessPoolExecutor(max_workers=args.workers) as pool, \
            (args.output/'trials.csv').open('x',encoding='utf-8',newline='') as file:
        writer = csv.writer(file,lineterminator='\n')
        writer.writerow(('n','donor','mode','box','sites','exchanges','rounds','count','side','seconds'))
        pending = [pool.submit(expand,job,args.beam,args.rounds) for job in jobs]
        finalists = []
        for done,future in enumerate(as_completed(pending),1):
            row,pose = future.result()
            n,m,tag = row[:3]
            writer.writerow(row)
            file.flush()
            if pose is not None and len(pose)==n:
                label = f'{m}_{tag}'
                if tag!='soft':
                    record(n,label,pose)
                spec = specs[n]
                finalists.append(pool.submit(refine,library,(n,label,done),pose,
                                               float(spec['published_side']),float(spec['incumbent_side'])))
            if done%12==0 or done==len(jobs):
                print(f'Finished {done}/{len(jobs)} donor-layer exchanges',flush=True)
        for future in as_completed(finalists):
            row,safe,_ = future.result()
            if safe is not None:
                record(row[0],row[1]+'_refit',safe)
    result = {'cases':len(jobs),'refits':len(finalists),'verified':checks,
              'best_side':{n:str(side) for n,side in best.items()}}
    (args.output/'result.json').write_text(json.dumps(result,indent=2)+'\n',encoding='utf-8')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output',type=Path)
    parser.add_argument('--source',type=Path,required=True)
    parser.add_argument('--library',type=Path,default=Path('autoresearch/temp1/pressure.dll'))
    parser.add_argument('--workers',type=int,default=4)
    parser.add_argument('--beam',type=int,default=5)
    parser.add_argument('--rounds',type=int,default=6)
    parser.add_argument('--donors',type=int,default=6)
    args = parser.parse_args()
    if min(args.workers,args.beam,args.rounds,args.donors)<=0:
        parser.error('Positive search budgets are required')
    run(args)
