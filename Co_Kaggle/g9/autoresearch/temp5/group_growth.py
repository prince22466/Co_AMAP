"""Repack a cavity and its nearby squares with one common temporary side length."""

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from decimal import Decimal
import json
from pathlib import Path
from time import perf_counter
from types import SimpleNamespace

import numpy as np

from autoresearch.common.geometry import save_candidates
from autoresearch.common.polish import decimal_rows
from autoresearch.temp4.tighten_roundtrip import evaluate_transports
from autoresearch.temp5.grow_insertions import cavities
from autoresearch.temp5.insertion_disjunction import InsertionMIP, blockers, close, controls, donor_jobs, orientations, residual
from autoresearch.temp5.long_rows import center_seed, checkpoint_starts
from autoresearch.temp5.refit import float_side
from autoresearch.temp5.setup import ROOT, targets


def growth_controls():
    raw = np.array([[.50,.50,0.],[1.50,.50,0.],[2.43,.50,0.]])
    trust = np.array([[.19,0.],[.18,0.],[.16,0.]])
    model = InsertionMIP(raw,2.77,trust,shared_sizes=[0,1],size_floor=.70)
    fitted,pose = model.solve(3.)
    assert fitted is not None and fitted.status==0
    size = fitted.x[model.size_index]
    np.testing.assert_allclose(size,2.77/3,atol=2e-7,rtol=0.)
    assert model.scale_index[0]==model.scale_index[1]==model.scale_index[2]
    assert residual(pose,2.77,size,[(0,size),(1,size)])<1e-8
    prepared = np.array([[.46,.50,0.],[1.37,.50,0.],[2.28,.50,0.]])
    model = InsertionMIP(prepared,2.77,trust,helpers=[0,1],free_insert=True,helper_floor=.72,size_floor=.72)
    fitted,pose = model.solve(3.,initial_size=.90,initial_helpers=.90)
    assert fitted is not None and fitted.status==0 and fitted.warm_start
    np.testing.assert_allclose(fitted.x[model.scale_index].sum(),2.77,atol=2e-7,rtol=0.)


def feasible_start(pose,box,selected):
    lower,upper = .55,1.
    for _ in range(13):
        mid = (lower+upper)/2
        error = residual(pose,box,mid,[(index,mid) for index in selected])
        if error<=3e-9:
            lower = mid
        else:
            upper = mid
    return lower


def choose_group(pose,near,size,count,angled):
    if not angled:
        return blockers(pose,size,near,count).tolist()
    delta = pose[:-1,:2]-pose[-1,:2]
    distance = np.linalg.norm(delta,axis=1)
    favored = abs(np.sin(2.*pose[:-1,2]))
    ranks = distance-.35*favored
    return np.argsort(ranks,kind='stable')[:count].tolist()


def neighboring_pocket(pose,point,box):
    options = cavities(pose[:-1],box,8,spacing=1.6)
    return next((other for _,other in options if np.linalg.norm(other[:2]-point[:2])>box/4.),None)


def trial(job):
    n,index,source,base,site,box,count,profile,seconds,gap,two_pockets,free_sizes,entering_floor = job
    watch = perf_counter()
    initial,point = site
    base,point = center_seed(base,point,initial,box)
    pose = np.vstack((base,point))
    distance = np.linalg.norm(pose[:,:2]-point[:2],axis=1)
    radius = 2.45+.13*count
    trust = np.where(distance<=radius,.24 if profile==0 else .44,0.)
    trust[-1] = .86 if profile==0 else 1.22
    remote = neighboring_pocket(pose,point,box) if two_pockets else None
    if remote is None:
        selected = choose_group(pose,trust,max(.56,initial),count,profile==1)
    else:
        shared = max(1,count//2)
        selected = choose_group(pose,trust,max(.56,initial),count-shared,profile==1)
        vector = remote[:2]-point[:2]
        offset = pose[:-1,:2]-point[:2]
        phase = np.clip(offset@vector/float(vector@vector),0.,1.)
        near_link = np.linalg.norm(offset-phase[:,None]*vector,axis=1)<1.50
        trust[:-1][near_link] = np.maximum(trust[:-1][near_link],.16)
        near_remote = np.linalg.norm(pose[:-1,:2]-remote[:2],axis=1)<2.3
        trust[:-1][near_remote] = np.maximum(trust[:-1][near_remote],.37)
        other = pose.copy()
        other[-1] = remote
        remote_trust = np.r_[np.where(near_remote,trust[:-1],0.),.65]
        alternate = choose_group(other,remote_trust,.92,count,profile==1)
        selected.extend([i for i in alternate if i not in selected][:shared])
    trust[selected] = .48 if profile==0 else .77
    warm = feasible_start(pose,box,selected)
    floor = min(.965,max(.68,warm-.010))
    angles = orientations(pose,warm,trust) if profile else {}
    shared = [] if free_sizes else selected
    helpers = selected if free_sizes else []
    model = InsertionMIP(pose,box,trust,angles,shared_sizes=shared,helpers=helpers,free_insert=free_sizes,
                         helper_floor=max(.66,floor-.06),fixed_outer=2.7+count*.08,
                         size_floor=max(floor,entering_floor),gap=gap,
                         extra_centers=[remote[:2]] if remote is not None else ())
    fitted,packed = model.solve(seconds,initial_size=max(floor,warm-2e-5),
                                initial_helpers=max(floor,warm-2e-5) if free_sizes else None)
    size,error,bound = None,None,None
    group = []
    if packed is not None:
        size = float(fitted.x[model.size_index])
        group = [(i,float(fitted.x[model.scale_index[i]])) for i in selected]
        error = residual(packed,box,size,group)
    if fitted is not None:
        ceiling = getattr(fitted,'mip_dual_bound',None)
        if not free_sizes and ceiling is not None and np.isfinite(ceiling):
            bound = -float(ceiling)
    record = dict(n=n,index=index,source=source,profile=profile,group_count=len(selected)+1,
                  group_indices=selected,initial=float(initial),warm_size=warm,minimum_side=max(floor,entering_floor),
                  size=size,residual=error,helper_sizes=group,upper_bound=bound,angle_choices=sum(map(len,angles.values())),
                  area_deficit=1.-size**2+sum(1.-width**2 for _,width in group) if size is not None else None,
                  remote=remote.tolist() if remote is not None else None,free_sizes=free_sizes,
                  status=fitted.status if fitted is not None else 'pruned',warm_used=fitted.get('warm_start',False) if fitted is not None else False,
                  branch_nodes=getattr(fitted,'mip_node_count',None),disjunctions=model.groups,movable=len(model.active),
                  seconds=perf_counter()-watch)
    return record,packed


def starts(args,specs):
    if args.checkpoints:
        yield from checkpoint_starts(args,specs)
    else:
        initial = SimpleNamespace(only_extra=args.only_extra,extra_donors=args.extra_donors,profiles=[0],
                                  band_turns=[],sites=args.sites,seconds=args.seconds,angles=False,helpers=0,fixed_outer=0.)
        for n,_,source,base,site,box,*_ in donor_jobs(initial,specs):
            yield n,source,base,site,box


def rebalance(job):
    n,index,source,pose,record,box,profile,seconds,gap = job
    watch = perf_counter()
    selected = record['group_indices']
    initial = record['size']
    distance = np.linalg.norm(pose[:,:2]-pose[-1,:2],axis=1)
    trust = np.where(distance<3.65,.18 if profile==0 else .30,0.)
    trust[selected] = .45 if profile==0 else .66
    trust[-1] = .67 if profile==0 else .92
    palette = orientations(pose,initial,trust) if profile==1 else {}
    floor = max(.66,min(.94,initial-.11))
    model = InsertionMIP(pose,box,trust,palette,helpers=selected,helper_floor=floor,free_insert=profile==0,
                         fixed_outer=2.8,size_floor=floor,gap=gap)
    fitted,packed = model.solve(seconds,1. if profile else initial,initial_helpers=initial)
    size,error,area_deficit = None,None,None
    helpers = []
    if packed is not None:
        size = float(fitted.x[model.size_index])
        helpers = [(i,float(fitted.x[model.scale_index[i]])) for i in selected]
        error = residual(packed,box,size,helpers)
        area_deficit = float(1.-size**2+sum(1.-length**2 for _,length in helpers))
    outputs = dict(n=n,index=index,source=source,profile=profile,group_count=len(selected)+1,
                   group_indices=selected,initial=initial,size=size,residual=error,helper_sizes=helpers,
                   area_deficit=area_deficit,status=fitted.status if fitted is not None else 'pruned',
                   warm_used=fitted.get('warm_start',False) if fitted is not None else False,
                   branch_nodes=getattr(fitted,'mip_node_count',None),disjunctions=model.groups,movable=len(model.active),
                   starting_deficit=record['area_deficit'],seconds=perf_counter()-watch)
    return outputs,packed


def rebalance_jobs(args,specs):
    index = 0
    candidates = {n:[] for n in specs}
    for path in args.rebalance:
        with (path/'trials.jsonl').open(encoding='utf-8') as journal:
            details = {r['index']:r for r in map(json.loads,journal)}
        with np.load(path/'partial_witnesses.npz') as layouts:
            for key in layouts.files:
                _,amount,slot = key.split('_')
                n = int(amount)
                if n in candidates:
                    candidates[n].append((details[int(slot)],layouts[key],path.name))
    for n,choices in candidates.items():
        box = float(specs[n]['published_side'])-6e-7
        for r,pose,source in sorted(choices,key=lambda row:(row[0]['area_deficit'],row[0]['index']))[:args.sites]:
            for profile in args.profiles:
                yield n,index,f"{source}_{r['index']}",pose,r,box,profile,args.seconds,args.gap
                index += 1


def run(args):
    controls()
    growth_controls()
    specs = {int(r['n']):r for r in targets() if int(r['n']) in args.sizes}
    best = {n:Decimal(r['incumbent_side']) for n,r in specs.items()}
    library = (ROOT/'grow_energy.dll').resolve()
    jobs = []
    if args.rebalance:
        jobs = list(rebalance_jobs(args,specs))
    else:
        for n,source,base,site,box in starts(args,specs):
            for count in args.groups:
                for profile in args.profiles:
                    jobs.append((n,len(jobs),source,base,site,box,count,profile,args.seconds,args.gap,
                                 args.two_pockets,args.free_sizes,args.entering_floor))
    if specs.keys()-{j[0] for j in jobs}:
        raise ValueError('Provide a start for each requested puzzle')
    args.output.mkdir(parents=True,exist_ok=False)
    checked = []
    stored = []
    wins = {}
    with ProcessPoolExecutor(max_workers=args.workers) as pool, \
            (args.output/'trials.jsonl').open('x',encoding='utf-8') as journal:
        solve = rebalance if args.rebalance else trial
        tasks = [pool.submit(solve,job) for job in jobs]
        for k,future in enumerate(as_completed(tasks),1):
            row,pose = future.result()
            journal.write(json.dumps(row)+'\n')
            journal.flush()
            if pose is not None and row['residual']<=4e-8:
                stored.append((row,pose))
            if k%8==0 or k==len(tasks):
                print(f'Screened {k}/{len(tasks)} group-size models',flush=True)
        refit_jobs = []
        finalists = []
        for n in specs:
            box = float(specs[n]['published_side'])-6e-7
            options = sorted((r for r in stored if r[0]['n']==n),key=lambda r:(r[0]['area_deficit'],r[0]['index']))
            finalists.extend(options[:args.finalists])
            for r,pose in options[:args.finalists]:
                for margin in args.margins:
                    refit_jobs.append(pool.submit(close,(r,pose,box,float(best[n]),library,margin,0)))
        np.savez_compressed(args.output/'partial_witnesses.npz',**{
            f"case_{r['n']}_{r['index']}":pose for r,pose in finalists})
        for future in as_completed(refit_jobs):
            r,margin,trace,coords,checks,error,_ = future.result()
            n,index = r['n'],r['index']
            checked.append(dict(n=n,index=index,source=r['source'],margin=margin,trace=trace,checks=checks,violation=error))
            if checks and all(c['side'] for c in checks.values()):
                side = max(Decimal(c['side']) for c in checks.values())
                save_candidates(args.output/f'closest_{n}_{index}_{margin:.3f}.csv',{n:coords})
                if side<best[n]:
                    best[n] = side
                    wins[n] = coords
                    save_candidates(args.output/'verified_improvements.csv',wins)
                    print(f'n={n}: v20 accepted {side}',flush=True)
    report = dict(models=len(jobs),feasible=len(stored),refits=len(refit_jobs),checked=checked,
                  largest={n:max((r['size'] for r,_ in stored if r['n']==n),default=None) for n in specs},
                  smallest_deficit={n:min((r['area_deficit'] for r,_ in stored if r['n']==n),default=None) for n in specs},
                  best={n:str(side) for n,side in best.items()})
    (args.output/'result.json').write_text(json.dumps(report,indent=2)+'\n',encoding='utf-8')


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output',type=Path)
    parser.add_argument('--sizes',nargs='+',choices=(456,738,794),default=[456,738,794],type=int)
    parser.add_argument('--checkpoints',type=Path,nargs='+',default=[])
    parser.add_argument('--rebalance',type=Path,nargs='+',default=[])
    parser.add_argument('--extra-donors',type=Path,nargs='+',default=[])
    parser.add_argument('--only-extra',action='store_true')
    parser.add_argument('--sites',type=int,default=2)
    parser.add_argument('--groups',nargs='+',type=int,default=[4,8,14])
    parser.add_argument('--profiles',nargs='+',choices=(0,1),type=int,default=[0,1])
    parser.add_argument('--two-pockets',action='store_true',help='Allocate part of the group to a second gap elsewhere in the layout')
    parser.add_argument('--free-sizes',action='store_true',help='Let the selected squares redistribute size independently')
    parser.add_argument('--entering-floor',type=float,default=0.,help='Minimum side of the entering square when sizes can differ')
    parser.add_argument('--seconds',type=float,default=6.)
    parser.add_argument('--gap',type=float,default=9e-9)
    parser.add_argument('--margins',nargs='+',type=float,default=[0.,.027])
    parser.add_argument('--finalists',type=int,default=4)
    parser.add_argument('--workers',type=int,default=4)
    args = parser.parse_args()
    if min(*args.groups,args.sites,args.seconds,args.finalists,args.workers)<1 or min(*args.margins,args.gap)<0:
        parser.error('Use positive group sizes and search budgets, and nonnegative margins')
    if args.only_extra and not args.extra_donors:
        parser.error('--only-extra requires --extra-donors')
    if sum(bool(x) for x in (args.checkpoints,args.extra_donors,args.rebalance))>1:
        parser.error('Use one source type for each run')
    if not 0.<=args.entering_floor<=1. or (args.entering_floor and not args.free_sizes):
        parser.error('An entering size floor requires --free-sizes and must be between zero and one')
    run(args)
