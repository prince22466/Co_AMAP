"""Carry verified variable-size insertions through changing local neighborhoods."""

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from decimal import Decimal
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from autoresearch.common.geometry import save_candidates
from autoresearch.common.polish import CLEARANCE
from autoresearch.temp5.insertion_disjunction import MIN_SIDE, InsertionMIP, close, controls, donor_jobs, residual, trial
from autoresearch.temp5.setup import ROOT, targets


SEED_RUNS = (
    ('insertion_disjunction_pilot',0.,[]),
    ('insertion_bands_clearance',2.75,[]),
    ('insertion_bands_more_donors',2.85,[ROOT/'weld_verification/partial_738.csv',
     *(ROOT/f'dec10_family_border/border_{i}/partial_738.csv' for i in (1,2,3))]),
)


def start_jobs(specs,limit,seconds):
    offers = {n:[] for n in specs}
    for folder,fixed_outer,extra in SEED_RUNS:
        rows = [json.loads(line) for line in (ROOT/folder/'trials.jsonl').open(encoding='utf-8')]
        opts = SimpleNamespace(only_extra=bool(extra),extra_donors=extra,profiles=sorted({r['profile'] for r in rows}),
                               band_turns=[0.,45.,90.,135.],sites=4,seconds=seconds,angles=False,helpers=0,
                               fixed_outer=fixed_outer)
        book = {(j[0],j[2],j[6],j[10]):j for j in donor_jobs(opts,specs)}
        for r in rows:
            if r['n'] in specs and r['size'] and r['residual']<=4e-8:
                ident = r['n'],r['source'],r['profile'],r.get('turn')
                matches = book.get(ident)
                if matches is not None:
                    offers[r['n']].append((r['size'],folder,matches))
    index = 0
    for n,rows in offers.items():
        ordered = sorted(rows,key=lambda item:(-item[0],item[1],item[2][1]))
        picked = []
        occupied = set()
        for expected,folder,job in ordered:
            if job[2] not in occupied:
                picked.append((expected,folder,job))
                occupied.add(job[2])
            if len(picked)==limit:
                break
        for expected,folder,job in picked:
            yield (n,index,*job[2:]),dict(seed_run=folder,old_size=expected)
            index += 1


def next_jobs(beam,boxes,depth,seconds,first,pushes):
    for rank,(r,pose) in enumerate(beam):
        heading = ((r.get('turn') or 0.)+(45. if depth%2 else 90.))%180.
        raw = (r['size'],pose[-1])
        ordinary = ((0,None,None,False,1.9),(5,heading,None,depth%2==0,2.4))
        sideways = ((5,(heading+45.)%180.,(0,np.pi/2),False,2.25),
                    (7,heading,(1,-np.pi/2 if rank%2 else 0.),False,2.7))
        for profile,turn,push,angles,outer in (*ordinary,*(sideways if pushes else ())):
            job = (r['n'],first,r['source'],pose[:-1],raw,boxes[r['n']],profile,seconds,angles,0,turn,outer)
            floor = max(MIN_SIDE,r['size']-(.045 if push is not None else .007))
            yield job,dict(parent=r['index'],old_size=r['size'],push=push,floor=floor)
            first += 1


def retain(entries,n,limit):
    keep = []
    ordered = sorted((x for x in entries if x[0]['n']==n),key=lambda x:(-x[0]['size'],x[0]['index']))
    for record,pose in ordered:
        if any(record['source']==past['source'] and np.max(abs(pose-known))<.055 for past,known in keep):
            continue
        keep.append((record,pose))
        if len(keep)==limit:
            break
    return keep


def run_batch(pool,stream,jobs,stage):
    task = {}
    for job,meta in jobs:
        if stage==0:
            future = pool.submit(trial,job)
        else:
            future = pool.submit(trial,job,parent_size=meta['old_size'],hold_size=meta['floor'],push=meta['push'])
        task[future] = meta
    found = []
    for future in as_completed(task):
        r,pose = future.result()
        r.update(task[future],stage=stage)
        stream.write(json.dumps(r)+'\n')
        stream.flush()
        if pose is not None and r['residual']<=4e-8:
            found.append((r,pose))
    return found,len(task)


def warm_control():
    raw = np.array([[.54,.50,0.],[1.56,.50,0.],[2.43,.50,0.]])
    model = InsertionMIP(raw,2.92,np.array([.12,.12,.10]),rigid_groups=[[0,1]],size_floor=.68)
    result,pose = model.solve(3.,initial_size=.70)
    assert result.warm_start and result.status==0
    assert residual(pose,2.92,result.x[model.size_index])<1e-8
    np.testing.assert_allclose(result.x[model.size_index],.90-CLEARANCE,atol=1e-8,rtol=0.)


def run(args):
    controls()
    warm_control()
    specs = {int(r['n']):r for r in targets() if int(r['n']) in args.sizes}
    best = {n:Decimal(r['incumbent_side']) for n,r in specs.items()}
    boxes = {n:float(r['published_side'])-6e-7 for n,r in specs.items()}
    library = (ROOT/'grow_energy.dll').resolve()
    args.output.mkdir(parents=True,exist_ok=False)
    checked = []
    snapshots = []
    wins = {}
    with ProcessPoolExecutor(max_workers=args.workers) as pool, \
            (args.output/'trials.jsonl').open('x',encoding='utf-8') as journal:
        found,total = run_batch(pool,journal,start_jobs(specs,args.seeds,args.seed_seconds),0)
        if {r['n'] for r,_ in found}!=set(specs):
            raise RuntimeError('The seed pass needs at least one independently checked pose per case')
        for stage in range(args.rounds+1):
            if stage:
                # Keep the best fits across stages while exploring a separate beam of latest moves.
                batch = [item for p in specs for item in retain(fresh,p,args.beam)]
                for n in specs:
                    leader = retain(found,n,1)[0]
                    if all(r['index']!=leader[0]['index'] for r,_ in batch):
                        batch.append(leader)
                fresh,count = run_batch(pool,journal,next_jobs(batch,boxes,stage,args.seconds,total,not args.growth_only),stage)
                total += count
                found.extend(fresh)
            else:
                fresh = found.copy()
                count = total
            leaders = [item for n in specs for item in retain(found,n,args.beam)]
            states = {f"case_{r['n']}_{r['index']}":pose for r,pose in leaders}
            path = args.output/f'poses_{stage:02d}.npz'
            np.savez_compressed(path,**states)
            peak = {n:next(r['size'] for r,_ in leaders if r['n']==n) for n in specs}
            snapshots.append(dict(stage=stage,models=count,checked=len(fresh),largest=peak,
                                  poses=path.name,indices=[r['index'] for r,_ in leaders]))
            print(f'stage {stage}: {count} models, {len(fresh)} verified partial starts, sizes {peak}',flush=True)
            if all(size>=1.-2e-8 for size in peak.values()):
                break
        refs = [pool.submit(close,(r,x,boxes[n],float(best[n]),library,margin,tune))
                for n in specs for r,x in retain(found,n,args.finalists)
                for margin,tune in ((0.,args.tune),(.027,0))]
        for future in as_completed(refs):
            r,margin,trace,rows,checks,error,polish = future.result()
            n,index = r['n'],r['index']
            checked.append(dict(n=n,index=index,margin=margin,trace=trace,checks=checks,violation=error,
                                angle_polish=polish))
            lengths = [record['side'] for record in checks.values()] if checks else []
            if lengths and all(lengths):
                side = max(map(Decimal,lengths))
                save_candidates(args.output/f'closest_{n}_{index}_{margin:.3f}.csv',{n:rows})
                if side<best[n]:
                    best[n] = side
                    wins[n] = rows
                    save_candidates(args.output/'verified_improvements.csv',wins)
                    print(f'n={n}: v20 accepted {side}',flush=True)
    output = dict(models=total,snapshots=snapshots,refits=checked,best={n:str(v) for n,v in best.items()})
    (args.output/'result.json').write_text(json.dumps(output,indent=2)+'\n',encoding='utf-8')


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output',type=Path)
    parser.add_argument('--sizes',nargs='+',choices=(456,738,794),default=[456,738,794],type=int)
    parser.add_argument('--seeds',type=int,default=5)
    parser.add_argument('--beam',type=int,default=3)
    parser.add_argument('--rounds',type=int,default=4)
    parser.add_argument('--finalists',type=int,default=3)
    parser.add_argument('--tune',type=int,default=12)
    parser.add_argument('--seed-seconds',type=float,default=5.)
    parser.add_argument('--seconds',type=float,default=3.)
    parser.add_argument('--workers',type=int,default=4)
    parser.add_argument('--growth-only',action='store_true')
    args = parser.parse_args()
    if min(args.seeds,args.beam,args.rounds,args.finalists,args.seconds,args.seed_seconds,args.workers)<=0 or args.tune<0:
        parser.error('Use positive search budgets and a nonnegative angle polish budget')
    run(args)
