"""Optimize the two tilted grids and the upright seats in one conflict model."""

import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor, as_completed
import csv
from decimal import Decimal
from pathlib import Path
import json
from time import perf_counter

import numpy as np
from scipy.sparse import coo_matrix
from scipy.spatial import cKDTree

from local_patch import MARGIN, collides
from autoresearch.common.geometry import save_candidates
from autoresearch.common.polish import decimal_rows, half_extent, spans
from autoresearch.temp2.packing_sat import select
from autoresearch.temp4.tighten_roundtrip import evaluate_transports
from autoresearch.temp5.joint_seams import reduce_graph
from autoresearch.temp5.refit import refine
from autoresearch.temp5.seam_exchange import exchange
from autoresearch.temp5.setup import ROOT, targets


PITCH = 1.+8e-9
BORDER = 2e-8
DIVIDERS = [(angle,middle,0.) for angle in (0.,np.pi/4,-np.pi/4) for middle in (-.19,0.,.19)]
DIVIDERS += [(np.pi/4,-.035,bend) for bend in (-.5,.5)]
CUTS = ((.20,.20),(.37,.37),(.5,.5),(.63,.63),(.80,.80),(.25,.63),(.63,.25),
        (.37,.80),(.80,.37),(.24,.76),(.76,.24))


def halton(number,base):
    total,place = 0.,1.
    while number:
        place /= base
        total += place*(number%base)
        number //= base
    return total


def tilted(box,angle,px,py,spacing):
    extent = half_extent(angle)
    grid = np.arange(-30,31)
    u,v = np.meshgrid(grid+px,grid+py,indexing='ij')
    x = box/2+spacing*(u.ravel()*np.cos(angle)-v.ravel()*np.sin(angle))
    y = box/2+spacing*(u.ravel()*np.sin(angle)+v.ravel()*np.cos(angle))
    xy = np.column_stack((x,y))
    keep = ((xy>=extent+BORDER)&(xy<=box-extent-BORDER)).all(axis=1)
    return np.column_stack((xy[keep],np.full(np.count_nonzero(keep),angle)))


def upright(box,partition):
    across,per_side = divmod(partition,len(CUTS))
    boundary = lambda fraction: np.floor(box*fraction+.5)+(box%1)/2
    seam = boundary((.21,.36,.52,.67,.82)[across])
    bins = np.arange(int(box)+1)*PITCH+.5+BORDER
    bins = bins[bins<=box-.5-BORDER]
    x,y = np.meshgrid(bins,bins,indexing='ij')
    starts = np.column_stack((x.ravel(),y.ravel()))
    selected,unused = [],[]
    for sx in (0,1):
        for sy in (0,1):
            xy = np.where([sx,sy],box-starts,starts)
            cut = boundary(CUTS[per_side][sy])
            x,y = xy.T
            hit_x = x-.5>=cut if sx else x+.5<=cut
            hit_y = y-.5>=seam if sy else y+.5<=seam
            keep = hit_x&hit_y
            selected.append(xy[keep])
            unused.append(xy[~keep])
    def poses(items):
        result = np.vstack(items)
        return np.column_stack((result,np.zeros(len(result))))
    return poses(selected),poses(unused)


def arrangement(row,width):
    box,slack,spacing = (float(row[key]) for key in ('box','slack','spacing'))
    phase,region,partition = (int(row[key]) for key in ('phase','region','partition'))
    angle,offset,bend = DIVIDERS[region]
    axis = np.array([np.cos(angle),np.sin(angle)])
    perpendicular = axis[::-1]*[-1,1]
    left = tilted(box,float(row['angle_a']),halton(phase,2),halton(phase,3),spacing)
    right = tilted(box,float(row['angle_b']),halton(phase+1,5),halton(phase+1,7),spacing)
    def distance(layer):
        xy = layer[:,:2]-box/2
        return xy@axis-offset*box+bend*abs(xy@perpendicular)
    axes,extra = upright(box,partition)
    layers = [left[distance(left)<width],right[distance(right)>-width],axes]
    return layers,extra


def conflict_graph(poses,slack):
    pairs = cKDTree(poses[:,:2]).query_pairs(1.415,output_type='ndarray')
    i,j = pairs.T
    hit = collides(poses[i],poses[j],margin=MARGIN-slack)
    i,j = i[hit],j[hit]
    graph = coo_matrix((np.ones(2*len(i),dtype=bool),(np.r_[i,j],np.r_[j,i])),
                       shape=(len(poses),len(poses))).tocsr()
    return graph,np.column_stack((i,j))


def witness(poses,layers,graph):
    previous = layers
    for _ in range(5):
        states = {choice.tobytes():choice for state in previous for layer in layers
                  for choice in exchange(graph,state,layer)}
        selected = sorted(states.values(),key=lambda ids:(-len(ids),max(spans(poses[ids]))))[:5]
        if {ids.tobytes() for ids in selected}=={ids.tobytes() for ids in previous}:
            break
        previous = selected
    best = selected[0]
    if graph[best][:,best].nnz:
        raise RuntimeError('The matching witness contains a collision')
    return best


def optimize(job):
    index,row,wide,seconds = job
    start = perf_counter()
    n = int(row['n'])
    slack = float(row['slack'])
    groups,extra = arrangement(row,1.56 if wide else .69)
    joined = np.vstack(groups)
    _,lookup,inverse = np.unique(np.round(joined,9),axis=0,return_index=True,return_inverse=True)
    poses = joined[lookup]
    layers = [np.unique(layer) for layer in np.split(inverse,np.cumsum([len(x) for x in groups[:-1]]))]
    graph,edges = conflict_graph(poses,slack)
    initial = witness(poses,layers,graph)
    if wide:
        previous = poses.copy()
        added = cKDTree(poses[:,:2]).query(extra[:,:2])[0]>1e-7
        extra = extra[added]
        spacing = cKDTree(poses[initial,:2]).query(extra[:,:2])[0]
        # Offer additional upright phases near distinct vacancy sites.
        orders = np.argsort(-spacing,kind='stable')
        ext = extra[orders[:235]]
        poses = np.vstack((previous,ext))
        _,edges = conflict_graph(poses,slack)
    initial_count = len(initial)
    exact = None
    if initial_count>=n:
        exact,status,upper = poses[initial[:n]],'matching',len(poses)
        fixed,remaining = [],[]
    else:
        fixed,remaining,reduced,preferred = reduce_graph(len(poses),edges,initial)
        rest = poses[remaining]
        need = n-len(fixed)
        if need<=0:
            exact,status,upper = poses[fixed[:n]],'reduction',len(fixed)+len(rest)
        elif len(rest)<need:
            status,upper = 'reduction_bound',len(fixed)+len(rest)
        else:
            i,j = reduced.T
            solution,status,bound,*_ = select(rest,rest[preferred],i,j,need,seconds)
            upper = len(fixed)+bound
            if solution is not None:
                exact = np.vstack((poses[fixed],solution))
            elif status!='timeout' and need>0 and upper>=n-1 and not slack:
                solution,_,_,*_ = select(rest,rest[preferred],i,j,need-1,min(seconds,2.0))
                if solution is not None:
                    status = 'one_short'
                    exact = np.vstack((poses[fixed],solution))
    count = len(exact) if exact is not None else initial_count
    report = (n,index,row['box'],row['slack'],row['angle_a'],row['angle_b'],row['phase'],row['region'],row['partition'],
              wide,len(poses),len(fixed),len(remaining),initial_count,upper,status,count,perf_counter()-start)
    if exact is None and initial_count>=n-1:
        exact = poses[initial]
    return report,exact


def jobs(source, limit, seconds):
    for spec in targets():
        n = int(spec['n'])
        with (source/f'trials_{n}.csv').open(encoding='ascii',newline='') as file:
            rows = list(csv.DictReader(file))
        strict = float(spec['published_side'])
        groups = ([x for x in rows if float(x['box'])<strict],
                  [x for x in rows if float(x['box'])>strict and float(x['slack'])==0.],
                  [x for x in rows if float(x['slack'])>0.])
        for bucket,rows in enumerate(groups):
            if bucket==2:
                rows.sort(key=lambda x:(-min(int(x['count']),n),int(x['tilted']),float(x['box'])))
            else:
                rows.sort(key=lambda x:(-int(x['count']),float(x['side'])))
            used = set()
            for row in rows:
                mode = row['angle_a'],row['angle_b']
                if mode in used:
                    continue
                used.add(mode)
                yield row,True,seconds
                yield row,False,seconds
                if len(used)==limit:
                    break


def run(args):
    args.output.mkdir(parents=True,exist_ok=False)
    specimens = list(jobs(args.source,args.cases,args.seconds))
    specs = {int(row['n']):row for row in targets()}
    baseline = {n:Decimal(row['incumbent_side']) for n,row in specs.items()}
    library = args.library.resolve()
    statuses = Counter()
    verified = []
    winners = {}
    starts = {n:[] for n in specs}

    def record(n,index,pose,stage):
        coords = list(decimal_rows(pose))
        checks = evaluate_transports(n,coords)
        verified.append({'n':n,'index':index,'stage':stage,'checks':checks})
        values = [checks[k]['side'] for k in ('decimal','float64_round_trip')]
        if all(values):
            accepted = max(map(Decimal,values))
            save_candidates(args.output/f'closest_{n}_{index}_{stage}.csv',{n:coords})
            if accepted<baseline[n]:
                baseline[n] = accepted
                winners[n] = coords
                save_candidates(args.output/'verified_improvements.csv',winners)
                print(f'n={n}: v20 and round trip accept side {accepted}',flush=True)

    with ProcessPoolExecutor(max_workers=args.workers) as pool, \
            (args.output/'trials.csv').open('x',encoding='utf-8',newline='') as file:
        writer = csv.writer(file,lineterminator='\n')
        writer.writerow(('n','index','box','slack','angle_a','angle_b','phase','region','partition','wide',
                         'sites','fixed','remaining','matching_count','upper_bound','status','count','seconds'))
        pending = [pool.submit(optimize,(i,*entry)) for i,entry in enumerate(specimens)]
        full = 0
        for done,future in enumerate(as_completed(pending),1):
            row,pose = future.result()
            n,index = row[:2]
            statuses[row[15]] += 1
            writer.writerow(row)
            file.flush()
            if pose is not None and len(pose)==n:
                full += 1
                if not float(row[3]):
                    record(n,index,pose,'strict')
                starts[n].append((index,pose))
            if done%10==0 or done==len(specimens):
                print(f'Finished {done}/{len(specimens)} joint lattice models',flush=True)
        pending = []
        for n,seeds in starts.items():
            target = float(specs[n]['published_side'])
            for index,pose in sorted(seeds,key=lambda entry:max(spans(entry[1])))[:args.refits]:
                pending.append(pool.submit(refine,library,(n,'two_lattice_joint',index),pose,target,float(baseline[n])))
        for future in as_completed(pending):
            row,safe,_ = future.result()
            if safe is not None:
                record(row[0],row[2],safe,'refit')
    summary = {'cases':len(specimens),'statuses':dict(statuses),'full_starts':full,'refits':len(pending),
               'verified':verified,'best_side':{n:str(value) for n,value in baseline.items()}}
    (args.output/'result.json').write_text(json.dumps(summary,indent=2)+'\n',encoding='utf-8')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output',type=Path)
    parser.add_argument('--source',type=Path,default=ROOT/'two_lattices')
    parser.add_argument('--library',type=Path,default=Path('autoresearch/temp1/pressure.dll'))
    parser.add_argument('--seconds',type=float,default=5.)
    parser.add_argument('--cases',type=int,default=3)
    parser.add_argument('--workers',type=int,default=4)
    parser.add_argument('--refits',type=int,default=4)
    args = parser.parse_args()
    if min(args.seconds,args.cases,args.workers,args.refits)<=0:
        parser.error('Positive search budgets are required')
    run(args)
