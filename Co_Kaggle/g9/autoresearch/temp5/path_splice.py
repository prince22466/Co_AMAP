"""Recombine full layouts with intermediate positions along matched tile paths."""

import argparse
from contextlib import ExitStack
import csv
from itertools import combinations
import json
from pathlib import Path

import numpy as np
from pysat.solvers import Solver

from autoresearch.common.geometry import groups
from autoresearch.common.polish import half_extent, pair_geometry
from autoresearch.temp5.binary_splice import angular_delta, anchors, assignments, pairs, squeeze
from autoresearch.temp5.graft_augment_seeds import write
from autoresearch.temp5.setup import ROOT, targets


CAPS = (.0015,.0035,.007,.013,.024,.044,.069,.104,.152)


class ContactPaths:
    def __init__(self,first,second,box,intermediate=True,detour=0.):
        sizes = np.linalg.norm(second[:,:2]-first[:,:2],axis=1)
        relative = angular_delta(first[:,2],second[:,2])
        delta = np.c_[second[:,:2]-first[:,:2],relative]
        options = (.0,.14,.30,.50,.70,.86,1.) if intermediate else (0.,1.)
        common = (.0,.50,1.) if intermediate else options
        straight = [(value,0.) for value in options]
        regular = [(value,0.) for value in common]
        curved = sorted([*straight,*[(value,side*detour*np.sin(np.pi*value))
                                     for value in (.30,.50,.70) for side in (-1,1)]])
        states = [curved if detour and difference>.10 else straight if difference>.07 or abs(turn)>.035 else regular
                  for difference,turn in zip(sizes,relative,strict=True)]
        counts = np.asarray(list(map(len,states)))
        self.level,offsets = np.concatenate(states).T
        self.start = np.r_[0,np.cumsum(counts)[:-1]]
        self.end = np.cumsum(counts)-1
        self.owner = np.repeat(np.arange(len(first)),counts)
        self.poses = first[self.owner]+self.level[:,None]*delta[self.owner]
        transverse = np.c_[-delta[:,1],delta[:,0]]/np.maximum(sizes[:,None],1e-10)
        self.poses[:,:2] += offsets[:,None]*transverse[self.owner]
        a,b,*_,dot,_,support = pair_geometry(self.poses,1.42)
        overlap = support-np.max(abs(dot),axis=1)+2e-10
        hit = (self.owner[a]!=self.owner[b])&(overlap>0.)
        self.a,self.b,self.depth = a[hit],b[hit],overlap[hit]
        extent = half_extent(self.poses[:,2,None])
        self.wall = np.maximum(0.,np.maximum(extent-self.poses[:,:2],self.poses[:,:2]+extent-box).max(axis=1))
        constraints = []
        for a,b in zip(self.start,self.end,strict=True):
            ids = list(range(a+1,b+2))
            constraints.append(ids)
            constraints.extend([-i,-j] for i,j in combinations(ids,2))
        self.exclusive = constraints

    def clauses(self,cap):
        included = self.depth>cap
        pair = np.column_stack((-self.a[included]-1,-self.b[included]-1))
        unary = (-np.flatnonzero(self.wall>cap)-1)[:,None]
        return [*self.exclusive,*pair.tolist(),*unary.tolist()]

    def metrics(self,picked):
        present = np.zeros(len(self.poses),dtype=bool)
        present[picked] = True
        depth = self.depth[present[self.a]&present[self.b]]
        wall = self.wall[picked]
        worst = max(float(np.max(depth,initial=0.)),float(np.max(wall,initial=0.)))
        return worst,float(depth@depth+wall@wall),len(depth)

    def preferred(self,centers,anchors):
        root = self.owner
        first = centers[np.asarray(anchors[0])-1,:2].mean(axis=0)
        second = centers[np.asarray(anchors[1])-1,:2].mean(axis=0)
        direction = second-first
        length = max(float(np.linalg.norm(direction)),1e-8)
        signed = (centers[:,:2]-(first+second)/2)@direction/length
        middle = np.clip(.5+signed/5.,0.,1.)
        nearest = np.full(len(centers),np.inf)
        np.minimum.at(nearest,root,abs(middle[root]-self.level))
        score = abs(middle[root]-self.level)<=nearest[root]+1e-12
        options = np.arange(1,len(self.poses)+1)
        return np.where(score,options,-options).tolist()


def controls():
    a = np.array([[.55,.50,0.],[1.61,.50,0.],[2.75,.50,0.]])
    b = np.array([[.65,.50,0.],[1.79,.50,0.],[2.85,.50,0.]])
    fixed = ContactPaths(a,b,3.55,intermediate=False)
    mixed = ContactPaths(a,b,3.55)
    for model,wanted in ((fixed,False),(mixed,True)):
        with Solver(name='g3',bootstrap_with=model.clauses(5e-9)) as solver:
            assert solver.solve(assumptions=[int(model.end[0])+1,int(model.start[2])+1])==wanted
            if wanted:
                chosen = np.flatnonzero(np.asarray(solver.get_model()[:len(model.poses)])>0)
                assert len(chosen)==len(a) and model.metrics(chosen)[0]<5e-9
                assert .0<model.level[chosen[1]]<1.


def scan(first,second,box,strength,recipes,seed,budget,detour):
    first,second = squeeze(first,box,strength),squeeze(second,box,strength)
    selections,different = anchors(first,second,recipes,seed)
    model = ContactPaths(first,second,box,detour=detour)
    centers = (first+second)/2.
    accepted = []
    tested = unknown = 0
    with ExitStack() as session:
        solvers = [session.enter_context(Solver(name='g3',bootstrap_with=model.clauses(cap))) for cap in CAPS]
        for recipe,_,old_assumptions,_,dist,indices in selections:
            left = [abs(k) for k in old_assumptions if k<0]
            right = [k for k in old_assumptions if k>0]
            limits = [*[int(model.start[k-1])+1 for k in left],*[int(model.end[k-1])+1 for k in right]]
            threshold_pos = len(CAPS)-1
            top = solvers[threshold_pos]
            preferred = model.preferred(centers,(left,right))
            top.set_phases(literals=preferred)
            top.conf_budget(budget)
            found = top.solve_limited(assumptions=limits)
            tested += 1
            if found is None:
                unknown += 1
            if not found:
                continue
            picked = np.flatnonzero(np.asarray(top.get_model()[:len(model.poses)])>0)
            low,high = -1,threshold_pos
            while high-low>1:
                k = (high+low)//2
                solver = solvers[k]
                solver.set_phases(literals=preferred)
                solver.conf_budget(budget)
                found = solver.solve_limited(assumptions=limits)
                tested += 1
                if found is None:
                    unknown += 1
                if found:
                    high = k
                    picked = np.flatnonzero(np.asarray(solver.get_model()[:len(model.poses)])>0)
                else:
                    low = k
            assert np.array_equal(model.owner[picked],np.arange(len(first)))
            stats = model.metrics(picked)
            assert stats[0]<=CAPS[high]
            transition = model.level[picked][different]
            blended = int(np.count_nonzero((transition>.0)&(transition<1.)))
            accepted.append((stats,recipe,CAPS[high],blended,dist,indices,model.poses[picked]))
    return accepted,tested,unknown,len(selections),len(model.poses),len(model.a)


def run(args):
    controls()
    incumbent = dict(groups(ROOT/'incumbent.csv'))
    specs = {int(row['n']):row for row in targets() if int(row['n']) in args.sizes}
    args.output.mkdir(parents=True,exist_ok=False)
    summary = []
    with (args.output/'trials.csv').open('x',encoding='utf-8',newline='') as stream:
        writer = csv.writer(stream,lineterminator='\n')
        writer.writerow(('n','family','alignment','strength','recipe','threshold','max_violation',
                         'squared_violation','conflicts','intermediate','anchor_distance','anchors'))
        for n,spec in specs.items():
            box = float(spec['published_side'])+args.margin-4e-7
            finalists = []
            seen = set()
            counts = dict(n=n,box=box,sat_calls=0,limited=0,assumption_pairs=0,models=0,max_states=0,max_pair_terms=0)
            for label,a,b in pairs(n,incumbent):
                for first,second,detail in list(assignments(a,b,box))[:args.alignments]:
                    alignment = detail['index']
                    for strength in (.62,1.05):
                        seed = args.seed+317*n+alignment*177+int(100*strength)
                        out,tested,unknown,total,states,terms = scan(first,second,box,strength,args.recipes,
                                                                    seed,args.budget,args.detour)
                        counts['sat_calls'] += tested
                        counts['limited'] += unknown
                        counts['assumption_pairs'] += total
                        counts['models'] += 1
                        counts['max_states'] = max(states,counts['max_states'])
                        counts['max_pair_terms'] = max(terms,counts['max_pair_terms'])
                        for stats,recipe,cap,intermediate,dist,anchors_used,coords in out:
                            writer.writerow((n,label,alignment,strength,recipe,cap,*stats,intermediate,dist,anchors_used))
                            token = np.rint(coords/1e-5).astype(np.int32).tobytes()
                            if token in seen:
                                continue
                            seen.add(token)
                            finalists.append((*stats,label,alignment,recipe,strength,coords))
            finalists.sort(key=lambda pick:pick[:7])
            slots = [(f'{item[3]}_d{item[4]}_r{item[5]}_s{item[6]:.2f}',item[7]) for item in finalists[:args.keep]]
            write(args.output/f'rows_{n}.txt',n,slots)
            counts['best_max_violation'] = finalists[0][0] if finalists else None
            counts['unique'] = len(seen)
            summary.append(counts)
            stream.flush()
            print(f"n={n}: {counts['sat_calls']} SAT calls, {counts['limited']} reached the conflict budget, "
                  f"{len(seen)} distinct hybrids, lowest violation {counts['best_max_violation']}",flush=True)
    (args.output/'result.json').write_text(json.dumps(dict(runs=summary),indent=2)+'\n',encoding='utf-8')


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output',type=Path)
    parser.add_argument('--sizes',nargs='+',choices=(456,738,794),default=[738],type=int)
    parser.add_argument('--alignments',type=int,default=2)
    parser.add_argument('--recipes',type=int,default=32)
    parser.add_argument('--keep',type=int,default=10)
    parser.add_argument('--budget',type=int,default=650)
    parser.add_argument('--detour',type=float,default=0.)
    parser.add_argument('--margin',type=float,default=0.)
    parser.add_argument('--seed',type=int,default=434971)
    args = parser.parse_args()
    if min(args.alignments,args.recipes,args.keep,args.budget)<1:
        parser.error('Use positive search budgets')
    if args.detour<0.:
        parser.error('Use a nonnegative detour distance')
    run(args)
