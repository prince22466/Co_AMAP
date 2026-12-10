"""Switch several nearby separating faces in a shared angle and translation fit."""

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from decimal import Decimal
from itertools import combinations
import json
from pathlib import Path
from time import perf_counter

import numpy as np
from scipy.optimize import minimize

from autoresearch.common.geometry import groups, save_candidates
from autoresearch.common.polish import decimal_rows, half_extent, normalize, spans
from autoresearch.temp4.tighten_roundtrip import evaluate_transports
from autoresearch.temp5.angle_envelope import AngleEnvelope
from autoresearch.temp5.contact_continuation import changed_faces
from autoresearch.temp5.contact_duals import choices, open_clearances
from autoresearch.temp5.refit import refine
from autoresearch.temp5.rotating_contacts import contact_faces
from autoresearch.temp5.setup import ROOT, targets


def junction_plans(pose,limit,depth):
    primary = list(choices(pose,limit))
    i,j,_,_,_,relative,gap,face,other,reach,_ = contact_faces(pose,.19,.12)
    rows = np.arange(len(i))
    second = gap[rows,other]
    active = (gap[rows,face]<.085)&(second>-.30)&(second+reach[rows,other]>.002)
    points = (pose[i,:2]+pose[j,:2])/2
    found = set()
    for anchor in primary:
        a,b = anchor[:2]
        center = pose[[a,b],:2].mean(axis=0)
        distance = np.linalg.norm(points-center,axis=1)
        valid = active&(distance<3.2)&((i!=a)|(j!=b))
        weight = (1.+.65*(np.isin(i,[a,b])|np.isin(j,[a,b])))*(.65+.35*abs(np.sin(2.*relative)))
        rank = (.028+abs(second)+.05*distance)/weight
        nearby = np.flatnonzero(valid)
        nearby = nearby[np.argsort(rank[nearby],kind='stable')[:depth+1]]
        for count in (1,2):
            for k,selected in enumerate(combinations(nearby,count)):
                if k>=depth:
                    break
                cells = [tuple(map(int,(i[x],j[x],other[x],face[x]))) for x in selected]
                plan = tuple(sorted([anchor,*cells]))
                if plan not in found:
                    found.add(plan)
                    yield plan
    for branch in primary:
        yield (branch,)
    yield ()


def check_controls(warm=False):
    pose = np.array([[.5,.5,0.],[1.51,1.48,0.],[3.5,.5,0.],[4.51,1.48,0.]])
    one = (0,1,1,0)
    two = (2,3,1,0)
    existing = AngleEnvelope(pose,.62,one).solve(pose[:,2])
    updated = AngleEnvelope(pose,.62,branches=(one,)).solve(pose[:,2])
    assert existing is not None and updated is not None
    np.testing.assert_allclose(existing[0],updated[0],atol=1e-12,rtol=0.)
    both = AngleEnvelope(pose,.62,branches=(one,two),flip_depth=.009)
    assert np.count_nonzero(both.support_sign<0)==2
    assert np.allclose(both.offset[-2:],.009)
    assert list(zip(both.i[-2:],both.j[-2:]))==[(0,1),(2,3)]
    optional = AngleEnvelope(pose,.62,branches=(one,two),flip_depth=None)
    assert np.all(optional.support_sign==1.)
    if warm:
        warmed = AngleEnvelope(pose,.62,branches=(one, two),flip_depth=None,warm=True)
        for perturb in (0.,.002,-.006,.004):
            angles = pose[:,2]+np.array([perturb,0.,0.,-.5*perturb])
            plain,result = optional.solve(angles),warmed.solve(angles)
            assert plain is not None and result is not None and warmed.basis.valid
            np.testing.assert_allclose((plain[0],plain[-1]),(result[0],result[-1]),atol=2e-8,rtol=0.)


def improve_angles(base,branches,softness,reverse,trust,free,jitter,iterations,warm):
    model = AngleEnvelope(base,trust,allowances={item[:2]:softness for item in branches},
                          branches=branches,flip_depth=reverse,warm=warm)
    starting = base[:,2].copy()
    choice = starting[free]
    bounds = list(zip(choice-.095,choice+.095,strict=True))
    best = None
    valid = 0
    calls = 0

    def objective(angle):
        nonlocal best,valid,calls
        calls += 1
        full = starting.copy()
        full[free] = angle
        current = model.solve(full)
        if current is None:
            diff = angle-choice
            return model.side+3.+float(diff@diff),2.*diff
        score,gradient,_,_ = current
        valid += 1
        if best is None or score<best[0]:
            best = current
        return score,gradient[free]

    objective(choice)
    minimize(objective,choice+jitter,method='L-BFGS-B',jac=True,bounds=bounds,
             options={'maxiter':iterations,'maxls':16,'ftol':3e-13,'gtol':1e-8})
    return best,calls,valid,model.simplex_iterations


def screen(job):
    n,index,source,pose,branches,profile,budget,warm = job
    tick = perf_counter()
    ids = sorted({i for branch in branches for i in branch[:2]})
    distance = np.linalg.norm(pose[:,None,:2]-pose[ids,:2],axis=2).min(axis=1) if ids else np.zeros(n)
    mild = (distance<2.6)|(abs(pose[:,2])>.085)
    free = mild if profile==0 else (distance<4.2)|(abs(pose[:,2])>.014)
    rng = np.random.default_rng(n*419+index*701)
    jitter = np.zeros(int(free.sum()))
    if profile:
        jitter = rng.uniform(-.011,.011,size=int(free.sum())) * np.exp(-.4*distance[free])
    current = pose
    levels = ((.105,None,.24),(.042,.004,.19),(0.,.009,.14)) if branches else ((0.,None,.10),)
    trace = []
    for k,(allowance,reverse,trust) in enumerate(levels):
        outcome,calls,solved,iterations = improve_angles(current,branches,allowance,reverse,trust,free,
                                                         jitter if not k else np.zeros_like(jitter),budget,warm)
        if outcome is None:
            trace.append(dict(stage=k,lp_calls=calls,solved=solved,simplex=iterations,objective=None,elastic=None))
            continue
        loss,_,current,elastic = outcome
        # Keep each tile's local axes in the same frame throughout the forced switches.
        current[:,:2] -= (current[:,:2]-half_extent(current[:,2,None])).min(axis=0)
        trace.append(dict(stage=k,lp_calls=calls,solved=solved,simplex=iterations,objective=float(loss),elastic=float(elastic)))
    # Let the final exact compaction choose separating axes from the changed geometry.
    outcome,calls,solved,iterations = improve_angles(current,(),0.,None,.12,free,np.zeros_like(jitter),budget,warm)
    if outcome is not None:
        loss,_,current,elastic = outcome
        trace.append(dict(stage=len(levels),lp_calls=calls,solved=solved,simplex=iterations,objective=float(loss),elastic=float(elastic)))
    else:
        trace.append(dict(stage=len(levels),lp_calls=calls,solved=solved,simplex=iterations,objective=None,elastic=None))
    before = float(max(spans(pose)))
    safe = open_clearances(current)
    box = float(max(spans(safe))) if safe is not None else None
    reversed_faces = 0
    if branches:
        i,j,_,original = np.asarray(branches,dtype=int).T
        reversed_faces = changed_faces(current,(i,j),original)
    return dict(n=n,index=index,source=source,profile=profile,branches=branches,before=before,estimate=box,
                trace=trace,switched=reversed_faces,seconds=perf_counter()-tick),safe,current


def run(args):
    check_controls(args.warm)
    specs = {int(r['n']):r for r in targets() if int(r['n']) in args.sizes}
    best = {n:Decimal(r['incumbent_side']) for n,r in specs.items()}
    library = (ROOT/'grow_energy.dll').resolve()
    sources = args.seeds if args.only_seeds else [ROOT/'incumbent.csv',*args.seeds]
    jobs = []
    for path in sources:
        for n,coords in groups(path):
            if n not in specs:
                continue
            pose = normalize(np.asarray(coords,dtype=float))
            plans = ((),) if args.angle_only else junction_plans(pose,args.junctions,args.depth)
            for branches in plans:
                for profile in args.profiles:
                    jobs.append((n,len(jobs),path.as_posix(),pose,branches,profile,args.iterations,args.warm))
    missing = specs.keys()-{job[0] for job in jobs}
    if missing:
        raise ValueError(f'Provide a full layout for sizes {sorted(missing)}')
    args.output.mkdir(parents=True,exist_ok=False)
    cases,verified,winners = [],[],{}
    with ProcessPoolExecutor(max_workers=args.workers) as pool, \
            (args.output/'trials.jsonl').open('x',encoding='utf-8') as journal:
        requests = [pool.submit(screen,job) for job in jobs]
        for k,future in enumerate(as_completed(requests),1):
            row,safe,pose = future.result()
            cases.append((row,safe,pose))
            journal.write(json.dumps(row)+'\n')
            journal.flush()
            if k%10==0 or k==len(requests):
                print(f'Screened {k}/{len(requests)} contact-switch paths',flush=True)
        finalists = []
        for n in specs:
            for count in (0,1,2,3):
                eligible = [r for r in cases if r[0]['n']==n and len(r[0]['branches'])==count]
                eligible.sort(key=lambda r:(r[0]['estimate'] or np.inf,-r[0]['switched'],r[0]['index']))
                finalists.extend(eligible[:args.finalists])
        follow = {}
        for row,safe,pose in finalists:
            n,index = row['n'],row['index']
            follow[pool.submit(refine,library,(n,'junctions',index),pose,float(best[n])-.0002,float(best[n]))] = (row,safe)
        for complete in as_completed(follow):
            row,safe = follow[complete]
            details,repaired,_ = complete.result()
            n,index = row['n'],row['index']
            for attempt,placement in (('lp',safe),('refit',repaired)):
                coords = list(decimal_rows(placement)) if placement is not None else None
                checks = evaluate_transports(n,coords) if coords is not None else None
                verified.append(dict(n=n,index=index,source=row['source'],branches=row['branches'],switched=row['switched'],
                                     attempt=attempt,violation=details[3],additional_lps=details[-1],checks=checks))
                if checks and all(c['side'] for c in checks.values()):
                    side = max(Decimal(c['side']) for c in checks.values())
                    save_candidates(args.output/f'closest_{n}_{index}_{attempt}.csv',{n:coords})
                    if side<best[n]:
                        best[n] = side
                        winners[n] = coords
                        save_candidates(args.output/'verified_improvements.csv',winners)
                        print(f'n={n}: v20 accepted {side}',flush=True)
    summary = dict(paths=len(jobs),refits=len(finalists),verified=verified,best={n:str(side) for n,side in best.items()})
    (args.output/'result.json').write_text(json.dumps(summary,indent=2)+'\n',encoding='utf-8')


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output',type=Path)
    parser.add_argument('--sizes',nargs='+',choices=(456,738,794),default=[456,738,794],type=int)
    parser.add_argument('--seeds',nargs='*',type=Path,default=[])
    parser.add_argument('--only-seeds',action='store_true')
    parser.add_argument('--angle-only',action='store_true')
    parser.add_argument('--junctions',type=int,default=5)
    parser.add_argument('--depth',type=int,default=2)
    parser.add_argument('--iterations',type=int,default=7)
    parser.add_argument('--profiles',nargs='+',choices=(0,1),type=int,default=[0,1])
    parser.add_argument('--finalists',type=int,default=3)
    parser.add_argument('--workers',type=int,default=4)
    parser.add_argument('--warm',action='store_true')
    args = parser.parse_args()
    if min(args.junctions,args.depth,args.iterations,args.finalists,args.workers)<=0:
        parser.error('Use positive search budgets')
    if args.only_seeds and not args.seeds:
        parser.error('--only-seeds requires --seeds')
    run(args)
