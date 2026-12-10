"""Reduce overlap within the discrete states of a saved splice."""

import argparse
import ast
import csv
from pathlib import Path

import numpy as np
from scipy.sparse import coo_matrix

from autoresearch.common.geometry import groups
from autoresearch.temp5.binary_splice import assignments, pairs, squeeze
from autoresearch.temp5.graft_augment_seeds import write
from autoresearch.temp5.path_splice import ContactPaths
from autoresearch.temp5.seam_refill import load
from autoresearch.temp5.setup import ROOT, targets


def decode(model,pose):
    states = np.empty(len(pose),dtype=int)
    for i,(start,end) in enumerate(zip(model.start,model.end,strict=True)):
        offsets = model.poses[start:end+1]-pose[i]
        distance = np.sum(offsets**2,axis=1)
        j = int(np.argmin(distance))
        if distance[j]>2e-24:
            raise ValueError(f'Tile {i} has no matching state in its original model')
        states[i] = start+j
    return states


def reduce_overlap(model,chosen,pinned,sweeps,seed):
    rng = np.random.default_rng(seed)
    original = model.metrics(chosen)
    cap = original[0]+1e-12
    graph = coo_matrix((np.r_[model.depth,model.depth],
                        (np.r_[model.a,model.b],np.r_[model.b,model.a])),
                       shape=(len(model.poses),len(model.poses))).tocsr()
    present = np.zeros(len(model.poses),dtype=bool)
    present[chosen] = True
    free = np.setdiff1d(np.arange(len(chosen)),pinned)

    def local(state):
        begin,end = graph.indptr[state:state+2]
        depths = graph.data[begin:end][present[graph.indices[begin:end]]]
        wall = model.wall[state]
        largest = max(wall,float(np.max(depths,initial=0.)))
        return float(depths@depths)+wall**2 if largest<=cap else np.inf

    edits = 0
    for _ in range(sweeps):
        previous = edits
        for owner in rng.permutation(free):
            current = chosen[owner]
            present[current] = False
            start,end = model.start[owner],model.end[owner]
            best,energy = current,local(current)
            for state in range(start,end+1):
                if state!=current:
                    value = local(state)
                    if value<energy-2e-13:
                        best,energy = state,value
            present[best] = True
            chosen[owner] = best
            edits += best!=current
        if edits==previous:
            break
    revised = model.metrics(chosen)
    assert revised[0]<=cap and revised[1]<=original[1]+2e-10
    return model.poses[chosen],original,revised,int(edits)


def run(args):
    incumbent = dict(groups(ROOT/'incumbent.csv'))
    specs = {int(row['n']):row for row in targets() if int(row['n']) in args.sizes}
    args.output.mkdir(parents=True,exist_ok=False)
    with (args.input/'trials.csv').open(encoding='utf-8',newline='') as stream:
        rows = {(int(r['n']),r['family'],int(r['alignment']),int(r['recipe']),float(r['strength'])):r
                for r in csv.DictReader(stream)}
    with (args.output/'comparison.csv').open('x',encoding='utf-8',newline='') as stream:
        writer = csv.writer(stream,lineterminator='\n')
        writer.writerow(('n','recipe','changes','before_max','before_sum','before_pairs',
                         'after_max','after_sum','after_pairs'))
        for n,spec in specs.items():
            box = float(spec['published_side'])+args.margin-4e-7
            choices = {label:list(assignments(a,b,box)) for label,a,b in pairs(n,incumbent)}
            models = {}
            candidates = []
            for index,(_,label,pose) in enumerate(load(args.input/f'rows_{n}.txt')):
                family,alignment,recipe,strength = label.rsplit('_',3)
                key = family,int(alignment[1:]),float(strength[1:])
                if key not in models:
                    first,second,_ = choices[family][key[1]]
                    models[key] = ContactPaths(squeeze(first,box,key[2]),squeeze(second,box,key[2]),
                                               box,detour=args.detour)
                record = rows[n,family,key[1],int(recipe[1:]),key[2]]
                pinned = np.asarray(ast.literal_eval(record['anchors']),dtype=int)-1
                model = models[key]
                selected = decode(model,pose)
                fitted,original,revised,count = reduce_overlap(model,selected,pinned,args.sweeps,79837+index*731)
                writer.writerow((n,label,count,*original,*revised))
                candidates.append((revised[1],label,fitted,pose))
            mixed = []
            for _,label,optimized,raw in sorted(candidates,key=lambda x:x[:2]):
                mixed.extend(((f'{label}_energy',optimized),(f'{label}_raw',raw)))
            write(args.output/f'rows_{n}.txt',n,mixed)
            print(f'n={n}: optimized {len(candidates)} saved recipes',flush=True)


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('input',type=Path)
    parser.add_argument('output',type=Path)
    parser.add_argument('--sizes',nargs='+',choices=(456,738,794),default=[738],type=int)
    parser.add_argument('--detour',type=float,default=.105)
    parser.add_argument('--margin',type=float,default=0.)
    parser.add_argument('--sweeps',type=int,default=6)
    args = parser.parse_args()
    if args.sweeps<1 or args.detour<0.:
        parser.error('Use a positive sweep count and a nonnegative detour distance')
    run(args)
