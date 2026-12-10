"""Use SAT to move several groups of squares in a one-short packing together."""

import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor, as_completed
import csv
from decimal import Decimal
import json
from pathlib import Path
from threading import Timer
from time import perf_counter

import numpy as np
from scipy.spatial import cKDTree
from pysat.card import CardEnc, EncType
from pysat.solvers import Solver

from local_patch import MARGIN, collides
from autoresearch.common.geometry import groups, save_candidates
from autoresearch.common.polish import decimal_rows, half_extent, spans
from autoresearch.temp2.contact_sites import centers_at_contacts
from autoresearch.temp2.insertion_relax import insertions
from autoresearch.temp2.packing_sat import spatial_cover
from autoresearch.temp2.search_gpu import recenter
from autoresearch.temp3.prepare_requested import signature
from autoresearch.temp4.tighten_roundtrip import evaluate_transports
from autoresearch.temp5.refit import refine
from autoresearch.temp5.seam_refill import load
from autoresearch.temp5.setup import ROOT, targets


def seats(origin, incoming, box, rng):
    probes = [incoming]
    displacement = np.array([(step*x,step*y) for step in (.12,.28,.46)
                             for x,y in ((1,0),(-1,0),(0,1),(0,-1),(1,1),(1,-1),(-1,1),(-1,-1))])
    for angle_step in (0.,.07,-.07):
        alt = origin[:,None,:]+np.r_[0.,0.,angle_step]
        alt = np.broadcast_to(alt,(len(origin),len(displacement),3)).copy()
        alt[:,:,:2] += displacement
        probes.append(alt.reshape(-1,3))
    for _,candidate in insertions(origin,box,4,spacing=1.65):
        center = candidate[-1,:2]
        near = np.linalg.norm(origin[:,:2]-center,axis=1)<4.
        options = origin[near,2]
        sample = rng.choice(options,min(len(options),5),replace=False)
        angles = np.unique(np.r_[0.,np.deg2rad([-40,-30,-20,-10,10,20,30,40]),np.round(sample,3)])
        probes.extend(centers_at_contacts(origin,center,3.8,box,angles))
    positions = np.vstack(probes)
    positions[:,2] = (positions[:,2]+np.pi/4)%(np.pi/2)-np.pi/4
    half=half_extent(positions[:,2,None])
    return positions[((positions[:,:2]>=half+2e-8)&(positions[:,:2]<=box-half-2e-8)).all(axis=1)]


def blockers(positions, original, clearance=MARGIN):
    edges = cKDTree(positions[:,:2]).sparse_distance_matrix(
        cKDTree(original[:,:2]),1.415,output_type='ndarray'
    )
    i,j = edges['i'],edges['j']
    matched = collides(positions[i],original[j],margin=clearance)
    return i[matched],j[matched]


def shortlist(raw,original,limit,rng,soft):
    # Keep one representative per blocker set and rounded pose, even for narrow contacts.
    i,j=blockers(raw,original,MARGIN-soft)
    stats=np.bincount(i,minlength=len(raw))
    valid=np.flatnonzero(stats<=4)
    records={}
    keys=np.column_stack((np.rint(raw[:,:2]/.055),np.rint(raw[:,2]/.045))).astype(np.int32)
    order=np.lexsort((j,i))
    i,j=i[order],j[order]
    start=np.searchsorted(i,valid)
    for k,index in enumerate(valid):
        lock=tuple(map(int,j[start[k]:start[k]+stats[index]]))
        token=lock,tuple(keys[index])
        records.setdefault(token,index)
    options={}
    for (lock,_),index in records.items():
        options.setdefault(lock,[]).append(index)
    kept=[]
    # Cycle through blocker sets before retaining another pose from the same set.
    shuffled=[(lock,rng.permutation(indices)) for lock,indices in options.items()]
    shuffled.sort(key=lambda item:(len(item[0]),item[0]))
    for layer in range(10):
        for lock,indices in shuffled:
            if layer<len(indices):
                kept.append((lock,int(indices[layer])))
            if len(kept)==limit:
                break
        if len(kept)==limit:
            break
    candidates=raw[[i for _,i in kept]]
    conflicts=[lock for lock,_ in kept]
    return candidates,conflicts


def decide(original, candidates, blocked, budget, seconds, soft=0.):
    count=len(original)
    start=perf_counter()
    if not len(candidates):
        return ('no_seats',0,0,0,0.,0.),None
    groups=spatial_cover(candidates[:,:2]/(1.-soft))
    cover_vars=list(range(count+len(candidates)+1,count+len(candidates)+len(groups)+1))
    # Each padding variable counts on both sides, so it leaves the net gain unchanged.
    padding=list(range(cover_vars[-1]+1,cover_vars[-1]+budget+1))
    keep_lower=CardEnc.atleast(cover_vars+padding,bound=budget+1,top_id=cover_vars[-1]+budget,
                               encoding=EncType.seqcounter)
    removed=CardEnc.atmost(list(range(1,count+1))+padding,bound=budget,top_id=keep_lower.nv,
                           encoding=EncType.seqcounter)
    tree=cKDTree(candidates[:,:2]); pairs=tree.query_pairs(1.415,output_type='ndarray')
    a,b=pairs.T
    conflict=collides(candidates[a],candidates[b],margin=MARGIN-soft)
    a,b=a[conflict],b[conflict]

    with Solver(name='g4') as solver:
        solver.append_formula(keep_lower.clauses)
        solver.append_formula(removed.clauses)
        cause=[[] for _ in original]
        for idx,lock in enumerate(blocked,count+1):
            for other in lock:
                solver.add_clause([-idx,int(other)+1])
                cause[other].append(idx)
        for idx,choices in enumerate(cause,1):
            solver.add_clause([-idx,*choices])
        for first,second in zip(padding,padding[1:]):
            solver.add_clause([first,-second])
        for x,y in zip(a,b,strict=True):
            solver.add_clause([-int(x)-count-1,-int(y)-count-1])
        for group,lit in zip(groups,cover_vars,strict=True):
            variables=[k+count+1 for k in group]
            solver.add_clause([-int(lit),*variables])
            for v in variables:
                solver.add_clause([-v,int(lit)])
        solver.set_phases([-i for i in range(1,len(candidates)+count+1)])
        setup=perf_counter()-start
        clock=perf_counter()
        timer=Timer(seconds,solver.interrupt)
        timer.start()
        try:
            decided=solver.solve_limited(expect_interrupt=True)
        finally:
            timer.cancel()
            timer.join()
        status='sat' if decided else ('timeout' if decided is None else 'unsat')
        metadata=(status,len(candidates)+count,len(groups),len(a),setup,perf_counter()-clock)
        if not decided:
            return metadata,None
        model={k for k in solver.get_model() if k>0}
    kept=[i for i in range(count) if i+1 not in model]
    added=[i for i in range(len(candidates)) if count+i+1 in model]
    result=np.vstack((original[kept],candidates[added]))
    if len(result)<count+1:
        raise RuntimeError('Model has too few selected square centers')
    return metadata,result[:count+1]


def region_decisions(pose,states,locked,box,radii,anchors,budgets,seconds,soft):
    fronts=[x[-1,:2] for _,x in insertions(pose,box,anchors,spacing=2.)]
    for radius in radii:
        for index,center in enumerate(fronts):
            active=np.linalg.norm(pose[:,:2]-center,axis=1)<=radius
            active_ids=np.flatnonzero(active)
            where={v:k for k,v in enumerate(active_ids)}
            used=[k for k,blockers in enumerate(locked)
                  if (np.linalg.norm(states[k,:2]-center)<=radius+.5
                      and all(b in where for b in blockers))]
            selection=states[used]
            blocked=[tuple(where[i] for i in locked[k]) for k in used]
            for budget in budgets:
                row,winner=decide(pose[active],selection,blocked,min(budget,len(active_ids)),seconds,soft)
                if winner is not None:
                    winner=np.vstack((pose[~active],winner))
                yield f'cavity{index}_radius{radius}',budget,len(used),row,winner
                if winner is not None:
                    return


def control():
    original=np.array([[.5,.5,0.],[1.50002,.5,0.],[.5,1.50002,0.]])
    cavity=np.array([[1.50002,1.50002,0.]])
    for budget in (0,2):
        table,answer=decide(original,cavity,[()],budget,3.)
        assert table[0]=='sat' and len(answer)==4
    table,answer=decide(original,np.array([[.5,.5,0.]]),[(0,)],2,3.)
    assert table[0]=='unsat' and answer is None


def search(job):
    n,label,index,pose,incoming,box,limit,budgets,seconds,radii,anchors,soft=job
    start=perf_counter()
    rng=np.random.default_rng(54607*n+index*17)
    raw=seats(pose,incoming,box,rng)
    states,locked=shortlist(raw,pose,limit,rng,soft)
    trials=[]
    winner=None
    if radii:
        decisions=region_decisions(pose,states,locked,box,radii,anchors,budgets,seconds,soft)
    else:
        decisions=(('board',budget,len(states),*decide(pose,states,locked,budget,seconds,soft))
                   for budget in budgets)
    for region,budget,count,row,winner in decisions:
        trials.append((n,f'{label}/{region}',index,box,budget,len(raw),count,*row,perf_counter()-start))
        if winner is not None:
            break
    return trials,winner


def run(args):
    control()
    specs={int(row['n']):row for row in targets() if int(row['n']) in args.sizes}
    if set(args.sizes)!=specs.keys():
        raise ValueError('Select only pinned Temp 5 targets')
    prior=dict(groups(ROOT/'predecessors.csv'))
    full=dict(groups(ROOT/'incumbent.csv'))
    jobs=[]
    for n,row in specs.items():
        pools=[] if args.seed_roots else [('predecessor',np.array(prior[n-1],dtype=float))]
        roots=args.seed_roots or [ROOT/'refreshed_fault',ROOT/'refreshed_fractional']
        for root in roots:
            _,_,candidate=next(load(root/f'seeds_{n}.txt'))
            if len(candidate)==n-1 and all(signature(candidate)!=signature(p) for _,p in pools):
                pools.append((root.name,candidate))
        for label,pose in pools[:args.layouts]:
            for slack in args.slacks:
                box=float(row['published_side'])+slack-5e-7
                original=recenter(pose,box)
                if max(spans(original))>box:
                    continue
                incoming=recenter(np.asarray(full[n],dtype=float),box)
                jobs.append((n,label,len(jobs),original,incoming,box,args.limit,args.budgets,args.seconds,
                             args.radii,args.anchors,args.soft))

    args.output.mkdir(parents=True,exist_ok=False)
    best={n:Decimal(row['incumbent_side']) for n,row in specs.items()}
    winners={}
    checks=[]
    refits=[]
    with ProcessPoolExecutor(max_workers=args.workers) as pool, \
            (args.output/'trials.csv').open('x',encoding='utf-8',newline='') as stream:
        writer=csv.writer(stream,lineterminator='\n')
        writer.writerow(('n','seed','index','box','budget','raw_sites','alternative_seats','status','total_seats',
                         'cliques','edges','setup_seconds','solve_seconds','job_seconds'))
        pending=[pool.submit(search,job) for job in jobs]
        for i,future in enumerate(as_completed(pending),1):
            results,accepted=future.result()
            writer.writerows(results)
            stream.flush()
            n,label,index,box=results[-1 if accepted is not None else 0][:4]
            counts=Counter(row[7] for row in results)
            print(f'{i}/{len(pending)} n={n} {label} box {box:.9f} '+', '.join(
                f'{count} {status}' for status,count in sorted(counts.items())),flush=True)
            if accepted is None:
                continue
            if args.soft:
                row,prepared,_=refine(args.library.resolve(),(n,label,index),accepted,
                                      float(specs[n]['published_side']),float(best[n]))
                refits.append(dict(n=n,source=label,index=index,target_violation=row[3],
                                   loss=row[4],dilated_side=row[5] if np.isfinite(row[5]) else None))
                if prepared is None:
                    continue
                accepted=prepared
            coords=list(decimal_rows(accepted))
            verification=evaluate_transports(n,coords)
            values=[verification[key]['side'] for key in ('decimal','float64_round_trip')]
            checks.append(dict(n=n,source=label,index=index,checks=verification))
            if all(values):
                length=max(map(Decimal,values))
                save_candidates(args.output/f'closest_{n}_{index}.csv',{n:coords})
                if length<best[n]:
                    best[n]=length
                    winners[n]=coords
                    save_candidates(args.output/'verified_improvements.csv',winners)
                    print(f'n={n}: v20 accepted {length}, target {specs[n]["published_side"]}',flush=True)
    (args.output/'result.json').write_text(json.dumps(dict(jobs=len(jobs),soft=args.soft,refits=refits,verified=checks,
        best_side={n:str(side) for n,side in best.items()}),indent=2)+'\n',encoding='utf-8')


if __name__ == '__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output',type=Path)
    parser.add_argument('--sizes',nargs='+',type=int,default=[456,738,794])
    parser.add_argument('--workers',type=int,default=3)
    parser.add_argument('--layouts',type=int,default=2)
    parser.add_argument('--seed-roots',nargs='+',type=Path)
    parser.add_argument('--limit',type=int,default=5800)
    parser.add_argument('--budgets',nargs='+',type=int,default=[4,8,14])
    parser.add_argument('--slacks',nargs='+',type=float,default=[0.,.008])
    parser.add_argument('--seconds',type=int,default=18)
    parser.add_argument('--radii',nargs='+',type=float)
    parser.add_argument('--anchors',type=int,default=3)
    parser.add_argument('--soft',type=float,default=0.)
    parser.add_argument('--library',type=Path,default=ROOT.parent/'temp1/pressure.dll')
    args=parser.parse_args()
    if (min(args.workers,args.layouts,args.limit,args.seconds,args.anchors,*args.budgets)<1
            or any(radius<=0 for radius in args.radii or ()) or not 0.<=args.soft<=.07):
        parser.error('Positive search budgets are required')
    run(args)
