"""Choose maximum-count perimeter grafts with the least allowed seam overlap."""

import argparse
import csv
from pathlib import Path

import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import breadth_first_order, maximum_flow

from autoresearch.common.polish import pair_geometry
from autoresearch.temp5.graft_augment_seeds import write
from autoresearch.temp5.seam_refill import load


GUARD = 2e-10


def cut(size_left, size_right, left, right, cost, hard):
    a = np.arange(size_left)
    b = size_left+np.arange(size_right)
    total = size_left+size_right
    source,sink = total,total+1
    primary = int(cost[~hard].sum())+1
    required = primary*(min(size_left,size_right)+1)
    if required>=np.iinfo(np.int32).max:
        raise ValueError('Flow instance exceeds integer capacity')
    capacities = np.r_[np.full(total,primary),np.where(hard,required,cost)]
    row = np.r_[np.full(size_left,source),b,left]
    col = np.r_[a,np.full(size_right,sink),size_left+right]
    network = coo_matrix((capacities,(row,col)),shape=(total+2,total+2),dtype=np.int32).tocsr()
    result = maximum_flow(network,source,sink)
    residual = network-result.flow
    residual.eliminate_zeros()
    reached = np.zeros(total+2,dtype=bool)
    reached[breadth_first_order(residual,source,directed=True,return_predecessors=False)] = True
    keep_a,keep_b = reached[a],~reached[b]
    assert not np.any(keep_a[left]&keep_b[right]&hard)
    return keep_a,keep_b


def controls():
    rng = np.random.default_rng(744103)
    for _ in range(220):
        size_left,size_right = rng.integers(1,5,2)
        grid = np.column_stack(np.where(rng.uniform(size=(size_left,size_right))<.75))
        left,right = grid.T
        hard = rng.uniform(size=len(left))<.55
        cost = rng.integers(1,37,len(left))

        def rank(a,b):
            crossing = a[left]&b[right]
            return -1 if np.any(crossing&hard) else (a.sum()+b.sum())*1000-int(cost[crossing].sum())

        keep_a,keep_b = cut(size_left,size_right,left,right,cost,hard)
        total = size_left+size_right
        exhaustive = -1
        for selected in range(1<<int(total)):
            mask = (selected>>np.arange(total))&1!=0
            exhaustive = max(exhaustive,rank(mask[:size_left],mask[size_left:]))
        assert rank(keep_a,keep_b)==exhaustive


def seam(left, right):
    size = len(left)
    i,j,*_,dot,_,support = pair_geometry(np.vstack((left,right)),1.42)
    valid = ((i<size)!=(j<size))
    a,b = np.where(i[valid]<size,i[valid],j[valid]),np.where(i[valid]<size,j[valid],i[valid])-size
    depth = support[valid]-np.max(abs(dot[valid]),axis=1)+GUARD
    yes = depth>0.
    return a[yes],b[yes],depth[yes]


def measurement(pose):
    _,_,*_,dot,_,support = pair_geometry(pose,1.42)
    depths = np.maximum(0.,support-np.max(abs(dot),axis=1))
    return float(np.max(depths,initial=0.)),float(depths@depths),int(np.count_nonzero(depths>5e-8))


def run(args):
    controls()
    args.output.mkdir(parents=True,exist_ok=False)
    with (args.output/'comparison.csv').open('x',encoding='utf-8',newline='') as stream:
        writer = csv.writer(stream,lineterminator='\n')
        writer.writerow(('n','recipe','profile','extra_allowance','size','max_overlap',
                         'squared_overlap','overlap_pairs'))
        for n in args.sizes:
            hosts = {label:pose for _,label,pose in load(args.inputs/f'hosts_{n}.txt')}
            winners = []
            with (args.pilot/f'offers_{n}.csv').open(encoding='ascii',newline='') as options:
                offers = {f"graft_{row['trial']}":row for row in csv.DictReader(options)}
            raw = {label:pose for _,label,pose in load(args.pilot/f'rows_{n}.txt')}
            for _,label,patch in load(args.pilot/f'rows_{n}.txt.patches'):
                offer = offers[label]
                host = hosts[offer['host']]
                u,v,depth = seam(patch,host)
                threshold = float(offer['minimum_overlap'])+1e-12
                before = measurement(raw[label])
                writer.writerow((n,label,'matching',0.,len(raw[label]),*before))
                changed = []
                for extra in args.extra_allowance:
                    for power in (1,2):
                        cost = 1+np.rint(depth**power*1800).astype(np.int32)
                        keep_a,keep_b = cut(len(patch),len(host),u,v,cost,depth>threshold+extra)
                        combined = np.vstack((patch[keep_a],host[keep_b]))
                        assert len(combined)>=n+int(offer['gain'])-1
                        combined = combined[:n]
                        stats = measurement(combined)
                        writer.writerow((n,label,f'cut_{power}',extra,len(combined),*stats))
                        changed.append((stats,power,extra,combined))
                stats,power,extra,pose = min(changed,key=lambda option:(option[0][1],option[0][0],option[1:3]))
                if stats[1]<before[1]-1e-10:
                    winners.append((stats[1]/max(before[1],1e-15),label,power,pose,raw[label]))
            winners.sort(key=lambda result:result[:3])
            chosen = []
            for _,label,power,pose,base in winners:
                chosen.extend(((f'{label}_cut{power}',pose),(f'{label}_matching',base)))
            if not chosen:
                chosen = [(f'{label}_matching',pose) for label,pose in raw.items()]
            write(args.output/f'rows_{n}.txt',n,chosen)
            print(f'n={n}: reduced seam energy for {len(winners)} of {len(offers)} recipes',flush=True)


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('inputs',type=Path)
    parser.add_argument('pilot',type=Path)
    parser.add_argument('output',type=Path)
    parser.add_argument('--sizes',nargs='+',choices=(456,738,794),default=[456,738,794],type=int)
    parser.add_argument('--extra-allowance',nargs='+',type=float,default=[0.])
    run(parser.parse_args())
