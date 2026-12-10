"""Recombine two complete packings under a cap on overlap and wall violations."""

import argparse
from contextlib import ExitStack
import csv
from itertools import product
import json
from pathlib import Path

import numpy as np
from pysat.solvers import Solver
from scipy.optimize import linear_sum_assignment
from scipy.spatial.distance import cdist

from autoresearch.common.geometry import groups
from autoresearch.common.polish import half_extent, pair_geometry, spans
from autoresearch.temp2.search_gpu import recenter
from autoresearch.temp5.balanced_sizes import references
from autoresearch.temp5.graft_augment_seeds import write
from autoresearch.temp5.setup import ROOT, targets


CAPS = (.0012,.0025,.0045,.0075,.012,.020,.033,.052,.082,.135,.21)
PERIOD = np.pi/2


def angular_delta(a,b):
    return (b-a+PERIOD/2)%PERIOD-PERIOD/2


def assignments(first,second,box):
    first = recenter(first,box)
    transformed = recenter(second,box)
    ranked = []
    for swap,sx,sy in product((False,True),(-1,1),(-1,1)):
        order = [1,0] if swap else [0,1]
        centers = (transformed[:,order]-box/2)*[sx,sy]+box/2
        angle = transformed[:,2]*(-1 if swap else 1)*sx*sy
        distance = cdist(first[:,:2],centers,metric='sqeuclidean')
        turn = angular_delta(first[:,2,None],angle[None,:])**2
        assignment = distance+turn
        i,j = linear_sum_assignment(assignment)
        cost = float(assignment[i,j].mean())
        ranked.append((cost,swap,sx,sy,np.c_[centers[j],angle[j]]))
    for index,(cost,swap,sx,sy,aligned) in enumerate(sorted(ranked,key=lambda item:item[:4])):
        yield first,aligned,dict(index=index,cost=cost,swap=swap,sign=[sx,sy])


def squeeze(pose,box,fraction):
    widths = spans(pose)
    scale = 1.-fraction*np.maximum(0.,widths-box)/widths
    result = recenter(pose,box)
    result[:,:2] = (result[:,:2]-box/2)*scale+box/2
    return result


class ContactStates:
    def __init__(self,choices,box):
        self.choices = choices
        self.n = n = choices.shape[1]
        centers = choices.reshape(2*n,3)
        a,b,*_,dot,_,support = pair_geometry(centers,1.42)
        penalty = support-np.max(abs(dot),axis=1)+2e-10
        paired = (a%n!=b%n)&(penalty>0.)
        self.i,self.j = a[paired]%n,b[paired]%n
        self.a,self.b = a[paired]//n,b[paired]//n
        self.depth = penalty[paired]
        extent = half_extent(centers[:,2,None])
        bounds = np.maximum(extent-centers[:,:2],centers[:,:2]+extent-box)
        self.wall = np.maximum(0.,bounds.max(axis=1)).reshape(2,n)

    def clauses(self,cap):
        touched = self.depth>cap
        i = (self.i[touched]+1)*(1-2*self.a[touched])
        j = (self.j[touched]+1)*(1-2*self.b[touched])
        mode,index = np.where(self.wall>cap)
        unary = ((index+1)*(1-2*mode))[:,None]
        return [[self.n,-self.n],*np.column_stack((i,j)).tolist(),*unary.tolist()]

    def metrics(self,choice):
        on = (choice[self.i]==self.a)&(choice[self.j]==self.b)
        tile_wall = self.wall[choice,np.arange(self.n)]
        depth = self.depth[on]
        length = max(float(np.max(tile_wall,initial=0.)),float(np.max(depth,initial=0.)))
        return length,float(depth@depth+tile_wall@tile_wall),int(on.sum())

    def coordinates(self,choice):
        return self.choices[choice,np.arange(self.n)]


def controls():
    rng = np.random.default_rng(753918)
    count = 0
    for _ in range(24):
        bases = np.array([[.55,.59,.12],[1.6,.59,-.3],[.58,1.61,.12],[1.61,1.60,.07],
                          [2.67,.66,.012],[2.65,1.62,-.13]])
        options = bases+rng.normal(0.,.20,(2,*bases.shape))
        states = ContactStates(options,3.21)
        bits = np.array(list(product((0,1),repeat=len(bases))))
        exact = np.array([states.metrics(b)[0] for b in bits])
        for cap in (.012,.066,.123,.23):
            with Solver(name='g3',bootstrap_with=states.clauses(cap)) as solver:
                for causes in ((1,-2),(-2,6),(-1,4),(-4,-5)):
                    remaining = np.ones(len(bits),dtype=bool)
                    for literal in causes:
                        remaining &= bits[:,abs(literal)-1]==(literal>0)
                    possible = bool(((exact<=cap)&remaining).any())
                    assert solver.solve(assumptions=list(causes))==possible
                    if possible:
                        choice = np.asarray(solver.get_model()[:states.n])>0
                        assert states.metrics(choice.astype(int))[0]<=cap
                    count += 1
    return count


def anchors(first,second,recipes,seed):
    rng = np.random.default_rng(seed)
    centers = (first[:,:2]+second[:,:2])/2
    difference = np.linalg.norm(first[:,:2]-second[:,:2],axis=1)
    different = (difference>.17)|(abs(angular_delta(first[:,2],second[:,2]))>.07)
    important = different&((abs(first[:,2])>.06)|(abs(second[:,2])>.06))
    options = np.flatnonzero(important if important.sum()>=12 else different)
    if len(options)<2:
        return [],different
    space = cdist(centers[options],centers[options])
    groups = np.argsort(space,axis=1,kind='stable')
    selections = []
    for i in range(recipes):
        j,k = rng.choice(len(options),2,replace=False)
        width = (1,3,5,8)[i%4]
        a,b = options[groups[j,:width]],options[groups[k,:width]]
        if np.intersect1d(a,b).size:
            continue
        direction = centers[options[k]]-centers[options[j]]
        middle = (centers[options[j]]+centers[options[k]])/2
        preference = ((centers-middle)@direction)>0.
        index = np.r_[a,b]+1
        assumptions = np.r_[-(a+1),b+1].tolist()
        phases = np.where(preference,np.arange(1,len(first)+1),-np.arange(1,len(first)+1))
        selections.append((i,width,assumptions,phases.tolist(),float(np.linalg.norm(direction)),index.tolist()))
    return selections,different


def scan(first,second,box,strength,recipes,seed):
    first,second = squeeze(first,box,strength),squeeze(second,box,strength)
    selections,different = anchors(first,second,recipes,seed)
    model = ContactStates(np.stack((first,second)),box)
    accepted = []
    tested = 0
    with ExitStack() as session:
        solvers = [session.enter_context(Solver(name='g3',bootstrap_with=model.clauses(cap))) for cap in CAPS]
        for recipe,width,assumptions,phases,dist,indices in selections:
            # Binary search the first feasible overlap cap for this anchor pair.
            low,high = -1,len(CAPS)-1
            if not solvers[high].solve(assumptions=assumptions):
                tested += 1
                continue
            tested += 1
            while high-low>1:
                k = (low+high)//2
                if solvers[k].solve(assumptions=assumptions):
                    high = k
                else:
                    low = k
                tested += 1
            solver = solvers[high]
            # Start free variables near the intended spatial split.
            solver.set_phases(literals=phases)
            assert solver.solve(assumptions=assumptions)
            tested += 1
            chosen = (np.asarray(solver.get_model()[:model.n])>0).astype(int)
            weight = int(chosen[different].sum())
            if min(weight,int(different.sum())-weight)<min(6,max(1,width)):
                continue
            stats = model.metrics(chosen)
            assert stats[0]<=CAPS[high]
            accepted.append((stats,recipe,CAPS[high],weight,int(different.sum()),dist,indices,model.coordinates(chosen)))
    return accepted,tested,len(selections)


def pairs(n,incumbent):
    first,second = references(n,incumbent)
    yield second[0],np.asarray(first[1],float),np.asarray(second[1],float)
    if n==738:
        path = ROOT/'periodic_hopper'/'closest_738_201269.csv'
        other = np.asarray(dict(groups(path))[n],float)
        yield 'periodic',np.asarray(first[1],float),other
    if n==456:
        path = ROOT/'weld_verification'/'closest_456.csv'
        other = np.asarray(dict(groups(path))[n],float)
        yield 'weld',np.asarray(first[1],float),other


def run(args):
    tests = controls()
    incumbent = dict(groups(ROOT/'incumbent.csv'))
    specs = {int(row['n']):row for row in targets() if int(row['n']) in args.sizes}
    args.output.mkdir(parents=True,exist_ok=False)
    summary = []
    with (args.output/'trials.csv').open('x',encoding='utf-8',newline='') as stream:
        writer = csv.writer(stream,lineterminator='\n')
        writer.writerow(('n','family','alignment','assignment_cost','strength','recipe','threshold','max_violation',
                         'squared_violation','conflicts','from_second','distinct','anchor_distance','anchors'))
        for n,spec in specs.items():
            box = float(spec['published_side'])+args.margin-4e-7
            finalists = []
            seen = set()
            counts = dict(n=n,box=box,assumption_pairs=0,sat_calls=0,threshold_sets=0,feasible=0)
            bases = []
            for label,a,b in pairs(n,incumbent):
                bases.extend(((f'{label}_a',squeeze(a,box,1.)),(f'{label}_b',squeeze(b,box,1.))))
                for first,second,details in list(assignments(a,b,box))[:args.alignments]:
                    alignment = details['index']
                    for strength in (.38,.78,1.12):
                        seed = args.seed+317*n+alignment*177+int(100*strength)
                        out,tested,total = scan(first,second,box,strength,args.recipes,seed)
                        counts['assumption_pairs'] += total
                        counts['sat_calls'] += tested
                        counts['threshold_sets'] += 1
                        counts['feasible'] += len(out)
                        for stats,recipe,cap,weight,distinct,dist,indexes,coords in out:
                            token = np.rint(coords/1e-5).astype(np.int32).tobytes()
                            writer.writerow((n,label,alignment,details['cost'],strength,recipe,cap,*stats,
                                             weight,distinct,dist,indexes))
                            if token in seen:
                                continue
                            seen.add(token)
                            finalists.append((*stats,label,alignment,recipe,strength,coords))
            finalists.sort(key=lambda pick:pick[:7])
            slots = [(f'{item[3]}_d{item[4]}_r{item[5]}_s{item[6]:.2f}',item[7]) for item in finalists[:args.keep]]
            slots.extend(bases)
            write(args.output/f'rows_{n}.txt',n,slots)
            counts['best_max_violation'] = finalists[0][0] if finalists else None
            counts['unique'] = len(seen)
            counts['controls'] = len(bases)
            summary.append(counts)
            stream.flush()
            print(f"n={n}: {counts['sat_calls']} SAT calls, {len(seen)} distinct hybrids, "
                  f"lowest violation {counts['best_max_violation']}",flush=True)
    (args.output/'result.json').write_text(json.dumps(dict(controls=tests,runs=summary),indent=2)+'\n',encoding='utf-8')


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output',type=Path)
    parser.add_argument('--sizes',nargs='+',choices=(456,738,794),default=[456,738,794],type=int)
    parser.add_argument('--alignments',type=int,default=3)
    parser.add_argument('--recipes',type=int,default=105)
    parser.add_argument('--keep',type=int,default=10)
    parser.add_argument('--margin',type=float,default=0.)
    parser.add_argument('--seed',type=int,default=1322413)
    args = parser.parse_args()
    if min(args.alignments,args.recipes,args.keep)<1:
        parser.error('Use positive search budgets')
    run(args)
