"""Slide the component packings of a fault chain and refill their complement."""

import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor, as_completed
import csv
from decimal import Decimal
import json
from pathlib import Path
from time import perf_counter

import numpy as np

from autoresearch.common.geometry import groups, save_candidates
from autoresearch.common.polish import decimal_rows, half_extent, spans
from autoresearch.temp2.packing_sat import select
from autoresearch.temp2.search_gpu import recenter
from autoresearch.temp4.tighten_roundtrip import evaluate_transports
from autoresearch.temp5.joint_seams import reduce_graph
from autoresearch.temp5.refit import refine
from autoresearch.temp5.seam_refill import load
from autoresearch.temp5.setup import ROOT, targets
from autoresearch.temp5.two_lattice_joint import BORDER, PITCH, conflict_graph, witness


MOVES = [(dx,dy,0.,0) for step in (.24,.60,1.0) for dx in (-step,0.,step) for dy in (-step,0.,step)
         if dx or dy]
MOVES += [(.11,-.11,a,f) for a in (-.039,0.,.039) for f in (0,1,2,3) if a or f]


def shifted(pose,box,move):
    dx,dy,angle,reflect = move
    result = pose.copy()
    center = result[:,:2].mean(axis=0)
    spread = result[:,:2]-center
    sx,sy = (-1 if reflect&1 else 1),(-1 if reflect&2 else 1)
    spread *= [sx,sy]
    c,s = np.cos(angle),np.sin(angle)
    result[:,:2] = spread@np.array([[c,s],[-s,c]]) + center + [dx,dy]
    result[:,2] = sx*sy*result[:,2] + angle
    ext = half_extent(result[:,2,None])
    return result[((result[:,:2]>=ext+BORDER)&(result[:,:2]<=box-ext-BORDER)).all(axis=1)]


def lattice_grid(box,phases):
    line = np.arange(int(box)+1)*PITCH+.5+BORDER
    line = line[line<=box-.5-BORDER]
    x,y = np.meshgrid(line,line,indexing='ij')
    result = np.column_stack((x.ravel(),y.ravel()))
    shifted = np.where(phases,box-result,result)
    return np.column_stack((shifted,np.zeros(len(result))))


def pack(job):
    n,index,box,pieces,base,predecessor,piece,move,grid,slack = job
    started = perf_counter()
    changed = shifted(pieces[piece],box,move) if move else pieces[piece]
    if not len(changed):
        return (n,index,box,slack,piece,move,grid,len(base),None,0.,'outside'),None,None
    supports = [candidate for k,candidate in enumerate(pieces) if k!=piece]
    used = [base,changed,*supports,lattice_grid(box,grid)]
    if not slack:
        used.append(predecessor)
    lengths = [len(g) for g in used]
    poses = np.vstack(used)
    _,ids,inverse = np.unique(np.round(poses,9),axis=0,return_index=True,return_inverse=True)
    sites = poses[ids]
    layers = [np.unique(layer) for layer in np.split(inverse,np.cumsum(lengths[:-1])) if len(layer)]
    graph,edges = conflict_graph(sites,slack)
    selected = witness(sites,layers,graph)
    shape = sites[selected[:n]]
    count = len(selected)
    status = 'full' if count>=n else 'partial'
    row = n,index,box,slack,piece,move,grid,count,float(max(spans(shape))),perf_counter()-started,status
    return row,shape,(sites,edges,selected)


def complete(n,sites,edges,selected,seconds):
    fixed,remaining,reduced,preferred = reduce_graph(len(sites),edges,selected)
    if len(fixed)>=n:
        return 'reduction',sites[fixed[:n]]
    need = n-len(fixed)
    if len(remaining)<need:
        return 'reduction_bound',None
    i,j = reduced.T
    candidates = sites[remaining]
    choice,status,*_ = select(candidates,candidates[preferred],i,j,need,seconds)
    return status,np.vstack((sites[fixed],choice)) if choice is not None else None


def run(args):
    specs = {int(row['n']):row for row in targets()}
    predecessors = dict(groups(ROOT/'predecessors.csv'))
    jobs = []
    for n,spec in specs.items():
        target = float(spec['published_side'])
        with (args.source/f'chain_{n}.csv').open(encoding='ascii',newline='') as file:
            chain = list(csv.DictReader(file))
        _,_,layout = next(load(args.source/f'seeds_{n}.txt'))
        sizes = [int(g['width'])*int(g['height'])+int(g['bonus']) for g in chain]
        if not sizes:
            continue
        for box,slack in ((target-1e-7,0.),(target+.008,.008)):
            base = recenter(layout,box)
            predecessor = np.asarray(predecessors[n-1],dtype=float)
            predecessor[:,:2] *= PITCH
            predecessor = recenter(predecessor,box)
            pieces = np.split(base,np.cumsum(sizes))[:-1]
            for i,_ in enumerate(pieces):
                for shift_no,move in enumerate((None,*MOVES)):
                    grid = ((shift_no//2)%2,shift_no%2)
                    jobs.append((n,len(jobs),box,pieces,base,predecessor,i,move,grid,slack))
    args.output.mkdir(parents=True,exist_ok=False)
    baseline = {n:Decimal(row['incumbent_side']) for n,row in specs.items()}
    winners = {}
    layouts = {n:[] for n in specs}
    checked = []
    offered = {}
    library = args.library.resolve()

    def record(n,index,pose,stage):
        rows = list(decimal_rows(pose))
        checks = evaluate_transports(n,rows)
        checked.append({'n':n,'index':index,'stage':stage,'checks':checks})
        values = [checks[k]['side'] for k in ('decimal','float64_round_trip')]
        if all(values):
            accepted = max(map(Decimal,values))
            save_candidates(args.output/f'closest_{n}_{index}_{stage}.csv',{n:rows})
            if accepted<baseline[n]:
                baseline[n] = accepted
                winners[n] = rows
                save_candidates(args.output/'verified_improvements.csv',winners)
                print(f'n={n}: v20 and round trip accept side {accepted}',flush=True)

    with ProcessPoolExecutor(max_workers=args.workers) as pool, \
            (args.output/'trials.csv').open('x',encoding='utf-8',newline='') as file:
        writer = csv.writer(file,lineterminator='\n')
        writer.writerow(('n','index','box','slack','piece','move','phase','count','side','seconds','status'))
        pending = [pool.submit(pack,job) for job in jobs]
        shortlist = {}
        for done,future in enumerate(as_completed(pending),1):
            row,shape,model = future.result()
            n,index,_,slack,piece = row[:5]
            writer.writerow(row)
            file.flush()
            if shape is not None and len(shape)==n:
                layouts[n].append((index,slack,shape))
            elif model is not None and row[7]>=n-2:
                key = (n,slack,piece)
                rank = (-row[7],-len(model[0]),row[8],index)
                if key not in shortlist or rank<shortlist[key][0]:
                    shortlist[key] = rank,index,model
            if done%60==0 or done==len(jobs):
                print(f'Finished {done}/{len(jobs)} fault-chain variants',flush=True)
        pending = {pool.submit(complete,key[0],*model,args.seconds):(key[0],index,key[1])
                   for key,(_,index,model) in shortlist.items()}
        statuses = Counter()
        for future in as_completed(pending):
            n,index,slack = pending[future]
            status,pose = future.result()
            statuses[status] += 1
            if pose is not None:
                layouts[n].append((index,slack,pose))
        pending = []
        for n,seeds in layouts.items():
            # Record exact witnesses; run the closer soft layouts through nonlinear repair.
            strict = sorted((x for x in seeds if not x[1]),key=lambda item:max(spans(item[2])))
            if strict:
                index,_,pose = strict[0]
                record(n,index,pose,'strict')
            target = float(specs[n]['published_side'])
            soft = sorted((x for x in seeds if x[1]),key=lambda item:max(spans(item[2])))
            offered[n] = len(seeds)
            for index,_,pose in soft[:args.finalists]:
                pending.append(pool.submit(refine,library,(n,'fault_rearrange',index),pose,target,float(baseline[n])))
        for future in as_completed(pending):
            row,safe,_ = future.result()
            if safe is not None:
                record(row[0],row[2],safe,'refit')
    summary = {'starts':len(jobs),'joint_cases':len(shortlist),'joint_statuses':dict(statuses),
               'full_count_starts':offered,'refits':len(pending),'verified':checked,
               'best_side':{n:str(side) for n,side in baseline.items()}}
    (args.output/'result.json').write_text(json.dumps(summary,indent=2)+'\n',encoding='utf-8')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output',type=Path)
    parser.add_argument('--source',type=Path,default=ROOT/'fault_chain')
    parser.add_argument('--library',type=Path,default=Path('autoresearch/temp1/pressure.dll'))
    parser.add_argument('--seconds',type=float,default=4.)
    parser.add_argument('--finalists',type=int,default=3)
    parser.add_argument('--workers',type=int,default=4)
    args = parser.parse_args()
    if min(args.seconds,args.finalists,args.workers)<=0:
        parser.error('Positive search budgets are required')
    run(args)
