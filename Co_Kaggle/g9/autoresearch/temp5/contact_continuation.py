"""Move load-bearing junctions by opening and re-closing a group of contacts."""

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import csv
from decimal import Decimal
import json
from pathlib import Path
from time import perf_counter

import numpy as np

from autoresearch.common.geometry import groups, save_candidates
from autoresearch.common.polish import decimal_rows, normalize, pair_geometry, spans
from autoresearch.temp4.tighten_roundtrip import evaluate_transports
from autoresearch.temp5.angle_envelope import AngleEnvelope
from autoresearch.temp5.contact_duals import choices, open_clearances
from autoresearch.temp5.setup import ROOT, targets
from autoresearch.temp5.stress_donors import load_bearing_pairs


def junctions(pose,limit):
    _,loaded = load_bearing_pairs(pose,limit)
    pivot_pairs = [pair[:2] for pair in loaded]
    pivot_pairs.extend(branch[:2] for branch in choices(pose,limit+2))
    centers = []
    for pair in pivot_pairs:
        center = pose[list(pair),:2].mean(axis=0)
        if all(np.linalg.norm(center-previous)>2.6 for previous in centers):
            centers.append(center)
            yield center
            if len(centers)==limit:
                break


def changed_faces(pose,edges,faces):
    i,j = edges
    di,dj = (pose[j,:2]-pose[i,:2]).T
    a,b = pose[i,2],pose[j,2]
    c,s = np.cos(a),np.sin(a)
    d,e = np.cos(b),np.sin(b)
    projections = np.column_stack((c*di+s*dj,-s*di+c*dj,d*di+e*dj,-e*di+d*dj))
    support = (1+abs(np.sin(b-a))+abs(np.cos(b-a)))/2
    original = abs(projections[np.arange(len(i)),faces])
    return int(np.count_nonzero(original<support-.007))


def release(job):
    n,index,label,parent,center,depth = job
    clock = perf_counter()
    i,j,_,_,_,_,dot,relative,support = pair_geometry(parent,1.49)
    middle = (parent[i,:2]+parent[j,:2])/2
    radius = np.linalg.norm(middle-center,axis=1)
    near = abs(dot).max(axis=1)-support<.04
    chosen = near&(radius<3.0)&(abs(np.sin(2*relative))>.16)
    keys = list(zip(i[chosen],j[chosen],strict=True))
    tapers = np.exp(-.5*(radius[chosen]/1.8)**2)
    faces = abs(dot[chosen]).argmax(axis=1)
    pose = parent.copy()
    best_side = np.inf
    best = None
    stages = []
    solved_count = 0
    for index_stage,remaining in enumerate((1.,.55,.27,.11,.035,0.,0.)):
        allowances = {pair:g*depth*remaining for pair,g in zip(keys,tapers,strict=True)}
        solver = AngleEnvelope(pose,.19 if remaining else .10,allowances=allowances)
        result = solver.solve(pose[:,2])
        if result is None:
            stages.append({'stage':index_stage,'solved':False})
            continue
        solved_count += 1
        loss,gradient,returned,slack = result
        angle = pose[:,2].copy()
        local = np.linalg.norm(pose[:,:2]-center,axis=1) < 3.8
        direction = gradient * (local | (abs(angle)>.024))
        scale = np.max(abs(direction))
        if scale>1e-10:
            for step in ((.016,.005) if remaining else (.006,.0015)):
                candidate = angle-step*direction/scale
                changed = solver.solve(candidate)
                if changed is not None and changed[0]<loss:
                    loss,_,returned,slack = changed
        # Recompute the preferred separating faces around the changed shape.
        pose = returned
        moves = changed_faces(pose,(i[chosen],j[chosen]),faces)
        legal = open_clearances(pose) if not remaining else None
        side = float(max(spans(legal))) if legal is not None else None
        if side is not None and side<best_side:
            best_side,best = side,legal
        stages.append({'stage':index_stage,'solved':True,'allowance_fraction':remaining,
                       'affine_side':float(max(spans(pose))),'elastic_slack':slack,
                       'switched_original_faces':moves,'safe_side':side})
    moves = changed_faces(pose,(i[chosen],j[chosen]),faces)
    return (n,index,label,*center,depth,len(keys),solved_count,moves,best_side,perf_counter()-clock),best,stages


def run(args):
    specs = {int(row['n']):row for row in targets()}
    selected = set(args.sizes or specs)
    if selected-specs.keys():
        raise ValueError('Select sizes from the Temp 5 targets')
    original = dict(groups(ROOT/'incumbent.csv'))
    with (ROOT/'results.csv').open(encoding='utf-8',newline='') as file:
        alternates = {int(row['n']):row['alternate_source'] for row in csv.DictReader(file)}
    explicit = {n:[] for n in selected}
    for path in args.seed_files or ():
        for n,coords in groups(path):
            if n in selected:
                explicit[n].append((path.stem,coords))
    if args.seed_files and any(not options for options in explicit.values()):
        raise ValueError('Provide a full explicit start for each selected size')
    jobs = []
    for n in sorted(selected):
        sources = [('incumbent',original[n])]
        if alternates.get(n):
            sources.append(('checked_alternate',dict(groups(Path(alternates[n])))[n]))
        if args.seed_files:
            sources = explicit[n]
        for label,rows in sources:
            pose = normalize(np.asarray(rows,dtype=float))
            for center in junctions(pose,args.junctions):
                for depth in (.11,.26):
                    jobs.append((n,len(jobs),label,pose,center,depth))
    args.output.mkdir(parents=True,exist_ok=False)
    nearest = {n:[] for n in selected}
    with ProcessPoolExecutor(max_workers=args.workers) as pool, \
            (args.output/'trials.csv').open('x',encoding='utf-8',newline='') as file, \
            (args.output/'stages.jsonl').open('x',encoding='utf-8') as trace:
        writer = csv.writer(file,lineterminator='\n')
        writer.writerow(('n','index','source','center_x','center_y','depth','released_contacts','solved_stages',
                         'changed_faces','estimated_side','seconds'))
        futures = [pool.submit(release,job) for job in jobs]
        for done,future in enumerate(as_completed(futures),1):
            row,safe,stages = future.result()
            writer.writerow(row)
            file.flush()
            trace.write(json.dumps({'index':row[1],'stages':stages})+'\n')
            if safe is not None:
                nearest[row[0]].append((row,safe))
            if done%10==0 or done==len(jobs):
                print(f'Finished {done}/{len(jobs)} contact-continuation paths',flush=True)
    best = {n:Decimal(specs[n]['incumbent_side']) for n in selected}
    verified = []
    winners = {}
    for n,results in nearest.items():
        for row,pose in sorted(results,key=lambda entry:entry[0][9])[:args.finalists]:
            coords = list(decimal_rows(pose))
            checks = evaluate_transports(n,coords)
            verified.append({'n':n,'index':row[1],'changed_faces':row[8],'checks':checks})
            values = [verified['side'] for verified in checks.values()]
            if all(values):
                accepted = max(map(Decimal,values))
                save_candidates(args.output/f'closest_{n}_{row[1]}.csv',{n:coords})
                if accepted<best[n]:
                    best[n] = accepted
                    winners[n] = coords
                    save_candidates(args.output/'verified_improvements.csv',winners)
                    print(f'n={n}: v20 and round trip accept side {accepted}',flush=True)
    summary = {'starts':len(jobs),'verified':verified,'best_side':{n:str(side) for n,side in best.items()}}
    (args.output/'result.json').write_text(json.dumps(summary,indent=2)+'\n',encoding='utf-8')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output',type=Path)
    parser.add_argument('--sizes',nargs='+',type=int)
    parser.add_argument('--seed-files',nargs='+',type=Path)
    parser.add_argument('--workers',type=int,default=3)
    parser.add_argument('--junctions',type=int,default=4)
    parser.add_argument('--finalists',type=int,default=3)
    args = parser.parse_args()
    if min(args.workers,args.junctions,args.finalists)<1:
        parser.error('Positive search budgets are required')
    run(args)
