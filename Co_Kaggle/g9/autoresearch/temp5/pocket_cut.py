"""Remove a loaded tile from a temporarily deformed layout and close the box."""

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from decimal import Decimal
from itertools import combinations
import json
from pathlib import Path
from time import perf_counter

import numpy as np

from autoresearch.common.contact_lp import Contacts
from autoresearch.common.geometry import save_candidates
from autoresearch.common.polish import decimal_rows, half_extent, pair_geometry
from autoresearch.temp2.search_gpu import Pressure, recenter
from autoresearch.temp4.tighten_roundtrip import evaluate_transports
from autoresearch.temp5.grow_insertions import cavities
from autoresearch.temp5.insertion_disjunction import close
from autoresearch.temp5.refit import assess, float_side, refine
from autoresearch.temp5.setup import ROOT, targets


def shell_pressure(pose,box):
    extent = half_extent(pose[:,2,None])
    walls = np.maximum(0.,np.column_stack((extent-pose[:,:2],pose[:,:2]+extent-box)))
    i,j,*_,dot,_,support = pair_geometry(pose,1.42)
    overlap = np.maximum(0.,support-abs(dot).max(axis=1))
    weight = overlap**2
    wall = np.sum(walls**2,axis=1)
    burden = wall+np.bincount(np.r_[i,j],weights=np.tile(weight,2),minlength=len(pose))
    return burden,wall,float(weight.sum()+wall.sum())


def controls():
    pose = np.array([[.51,.51,0.],[1.51,.51,0.],[.51,1.52,0.],[2.28,1.62,0.]])
    areas,_,total = shell_pressure(pose,2.1)
    assert np.argmax(areas)==3
    for tile,burden in enumerate(areas):
        reduced = np.delete(pose,tile,axis=0)
        np.testing.assert_allclose(shell_pressure(reduced,2.1)[2],total-burden,atol=1e-14,rtol=0.)


def cuts(pose,box,removals,count,dual=False):
    weight,wall,loss = shell_pressure(pose,box)
    most = np.argsort(-weight,kind='stable')[:max(removals,5)]
    primary = int(most[0])
    if dual:
        model = Contacts(pose,.22)
        result = model.lp(2.)
        if result.success:
            pair_count = len(model.i)
            active = -result.ineqlin.marginals[:pair_count]
            wall_load = -result.ineqlin.marginals[pair_count:].reshape(4,len(pose)).sum(axis=0)
            load = wall_load+np.bincount(np.r_[model.i,model.j],weights=np.tile(active,2),minlength=len(pose))
            most = np.argsort(-load,kind='stable')[:max(removals,5)]
    if count==1:
        order = list(dict.fromkeys([int(most[0]),int(wall.argmax()),*map(int,most)]))[:removals]
        return [(max(0.,loss-weight[tile]),(tile,)) for tile in order]
    candidates = list(dict.fromkeys([int(wall.argmax()),primary,*map(int,most)]))
    ranked = [(shell_pressure(np.delete(pose,list(removed),axis=0),box)[2],removed)
              for removed in combinations(candidates,count)]
    return sorted(ranked)[:removals]


def seeds(args,specs):
    starts = {n:[] for n in specs}
    for path in args.paths:
        with (path/'trials.jsonl').open(encoding='utf-8') as journal:
            details = {r['index']:r for r in map(json.loads,journal)}
        with np.load(path/'open_shapes.npz') as data:
            for entry in data.files:
                _,amount,slot = entry.split('_')
                n,index = int(amount),int(slot)
                if n not in specs:
                    continue
                row = details[index]
                box = float(specs[n]['published_side'])-8e-7
                pose = recenter(data[entry],box)
                ranked = cuts(pose,box,args.removals,args.drop)
                starts[n].append((min(slot[0] for slot in ranked),row['mode'],path.name,index,
                                  [slot[1] for slot in ranked],pose,box))
    return starts


def trim(job):
    n,index,source,label,parent,remove,box,iterations,dual = job
    start = perf_counter()
    native = Pressure(ROOT/'grow_energy.dll')
    pose = np.delete(parent,list(remove),axis=0)
    lp_side = None
    if dual:
        model = Contacts(pose,.24)
        result = model.lp(3.)
        if result.success:
            side,start_pose = model.realized(result)
            if start_pose is not None:
                lp_side,pose = side,start_pose
    trace = []
    for margin in (.024,.007,0.):
        working = box+margin
        pose = native.repair(pose,working,iterations if margin else iterations*2)
        _,(gap,loss) = assess(native,pose,working)
        trace.append(dict(side=working,violation=gap,loss=loss))
    fitted,(violation,loss) = assess(native,pose,box)
    side,safe = float_side(fitted)
    return dict(n=n,index=index,source=source,mode=label,removed=list(remove),side=side if np.isfinite(side) else None,
                lp_side=lp_side,
                violation=violation,loss=loss,trace=trace,seconds=perf_counter()-start),fitted,safe


def run(args):
    controls()
    specs = {int(r['n']):r for r in targets() if int(r['n']) in args.sizes}
    jobs = []
    for n,entries in seeds(args,specs).items():
        for mode in sorted({p[1] for p in entries}):
            selected = sorted((p for p in entries if p[1]==mode),key=lambda p:(p[0],p[3]))[:args.starts]
            for _,label,origin,slot,remove,pose,box in selected:
                if args.dual:
                    remove = [r[1] for r in cuts(pose,box,args.removals,args.drop,dual=True)]
                for tile in remove:
                    jobs.append((n,len(jobs),f'{origin}/{slot}',label,pose,tile,box,args.iterations,args.dual))
    if not jobs:
        raise ValueError('Provide a saved full layout from the wall-deformation search')
    args.output.mkdir(parents=True,exist_ok=False)
    native = (ROOT/'grow_energy.dll').resolve()
    results = []
    saved = []
    checked = []
    donors = []
    short_donors = []
    with ProcessPoolExecutor(max_workers=args.workers) as pool, \
            (args.output/'trials.jsonl').open('x',encoding='utf-8') as journal:
        tasks = [pool.submit(trim,job) for job in jobs]
        for k,future in enumerate(as_completed(tasks),1):
            row,pose,safe = future.result()
            results.append((row,pose,safe))
            journal.write(json.dumps(row)+'\n')
            journal.flush()
            if k%12==0 or k==len(jobs):
                print(f'Screened {k}/{len(jobs)} wall-closure removals',flush=True)
        pending = {}
        for n in specs:
            box = float(specs[n]['published_side'])-8e-7
            for mode in sorted({e[0]['mode'] for e in results if e[0]['n']==n}):
                subset = [r for r in results if r[0]['n']==n and r[0]['mode']==mode]
                subset.sort(key=lambda r:(r[0]['side'] or np.inf,r[0]['violation'],r[0]['index']))
                for row,pose,safe in subset[:args.finalists]:
                    work = pool.submit(refine,native,(n-args.drop,row['source'],row['index']),pose,box,box)
                    pending[work] = (row,safe)
        for future in as_completed(pending):
            row,safe = pending[future]
            evidence,closed,_ = future.result()
            n,index = row['n'],row['index']
            for phase,placement in (('screen',safe),('refit',closed)):
                coords = list(decimal_rows(placement)) if placement is not None else None
                count = n-args.drop
                checks = evaluate_transports(count,coords) if coords is not None else None
                entry = dict(n=n,index=index,source=row['source'],mode=row['mode'],removed=row['removed'],phase=phase,
                             checks=checks,violation=evidence[3],additional_lps=evidence[-1])
                checked.append(entry)
                if checks and all(c['side'] for c in checks.values()):
                    side = max(Decimal(c['side']) for c in checks.values())
                    path = args.output/f'partial_{n}_{index}_{phase}.csv'
                    save_candidates(path,{count:coords})
                    saved.append((n,side,path.as_posix()))
                    if side<Decimal(specs[n]['published_side'])-Decimal('.0000008'):
                        if args.drop==1:
                            donors.append((n,side,path.as_posix()))
                        else:
                            short_donors.append((n,side,path.as_posix(),placement))
        refill = []
        if args.refill:
            for n in specs:
                box = float(specs[n]['published_side'])-8e-7
                valid = sorted((r for r in short_donors if r[0]==n),key=lambda r:(r[1],r[2]))[:3]
                for _,_,source,pose in valid:
                    base = recenter(pose,box)
                    for capacity,site in cavities(base,box,2,spacing=1.6):
                        start = np.vstack((base,site))
                        row = dict(n=n-1,index=len(refill),source=source,size=min(.98,capacity),helper_sizes=[])
                        refill.append(pool.submit(close,(row,start,box,box,native,.022,0)))
        for future in as_completed(refill):
            row,margin,trace,coords,checks,error,_ = future.result()
            n,index = row['n']+1,row['index']
            checked.append(dict(n=n,index=index,source=row['source'],phase='refill',trace=trace,
                                checks=checks,violation=error))
            if checks and all(c['side'] for c in checks.values()):
                side = max(Decimal(c['side']) for c in checks.values())
                path = args.output/f'partial_{n}_{index}_refill.csv'
                save_candidates(path,{n-1:coords})
                if side<Decimal(specs[n]['published_side'])-Decimal('.0000008'):
                    donors.append((n,side,path.as_posix()))
    summarize = lambda entries: [dict(n=n,side=str(side),file=file) for n,side,file in sorted(entries)]
    summary = dict(paths=len(jobs),refits=len(pending),removed=args.drop,refill_paths=len(refill),checked=checked,
                   verified=summarize(saved),eligible=summarize(donors),short_eligible=summarize([r[:3] for r in short_donors]))
    (args.output/'result.json').write_text(json.dumps(summary,indent=2)+'\n',encoding='utf-8')


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output',type=Path)
    parser.add_argument('--paths',type=Path,nargs='+',required=True)
    parser.add_argument('--sizes',nargs='+',choices=(456,738,794),default=[456,738,794],type=int)
    parser.add_argument('--starts',type=int,default=3)
    parser.add_argument('--removals',type=int,default=3)
    parser.add_argument('--drop',choices=(1,2),type=int,default=1)
    parser.add_argument('--refill',action='store_true')
    parser.add_argument('--dual',action='store_true',help='Use fixed-angle contact loads to choose removals and seed the refit')
    parser.add_argument('--iterations',type=int,default=180)
    parser.add_argument('--finalists',type=int,default=2)
    parser.add_argument('--workers',type=int,default=4)
    args = parser.parse_args()
    if min(args.starts,args.removals,args.iterations,args.finalists,args.workers)<1:
        parser.error('Use positive search budgets')
    if args.refill and args.drop!=2:
        parser.error('--refill requires --drop 2')
    run(args)
