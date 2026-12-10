"""Repack a connected tilted band and its junctions in a target box."""

import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor, as_completed
import csv
from decimal import Decimal
import json
from pathlib import Path

import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree, distance

from local_patch import MARGIN, collides, vacant
from autoresearch.common.geometry import groups, save_candidates
from autoresearch.common.polish import decimal_rows, half_extent, pair_geometry
from autoresearch.temp2.contact_patch import cap_sites
from autoresearch.temp2.contact_sites import centers_at_contacts
from autoresearch.temp2.packing_sat import select
from autoresearch.temp2.search_gpu import Pressure, recenter
from autoresearch.temp4.tighten_roundtrip import evaluate_transports
from autoresearch.temp5.junction_scan import junctions
from autoresearch.temp5.local_shift import phase_alignment
from autoresearch.temp5.refit import assess, float_side
from autoresearch.temp5.setup import ROOT, reference, targets
from autoresearch.temp5.shifted_donors import sites, sources


PITCH = 1.000000008


def component_indices(pose):
    tilted = abs(pose[:,2])>.057
    i,j,*_,projections,_,support = pair_geometry(pose,1.44)
    close = np.abs(projections).max(axis=1)-support < .095
    relevant = close & tilted[i] & tilted[j]
    graph = coo_matrix((np.ones(int(relevant.sum())),(i[relevant],j[relevant])), shape=(len(pose),len(pose))).tocsr()
    _,labels = connected_components(graph,directed=False)
    return [np.flatnonzero((labels==k)&tilted) for k,n in Counter(labels[tilted]).most_common(3) if n>=8]


def components(pose):
    return [pose[index] for index in component_indices(pose)]


def join_components(bands):
    segments = [bands[0][:,:2]]
    for band in bands[1:]:
        left = np.vstack(segments)
        right = band[:,:2]
        separations = distance.cdist(left,right,metric='sqeuclidean')
        a,b = np.unravel_index(separations.argmin(),separations.shape)
        points = max(2, int(np.ceil(np.sqrt(separations[a,b])/.55))+1)
        segments += [np.linspace(left[a],right[b],points),right]
    return np.vstack(segments)


def narrow_grid(anchor, angle, box, tree, radius, shift):
    c,s = np.cos(angle),np.sin(angle)
    rotation = np.array([[c,s],[-s,c]])
    corner = np.array([[0,0],[0,box],[box,0],[box,box]])
    uv = (corner-anchor)@rotation.T / PITCH
    lo = np.floor(uv.min(axis=0)).astype(int)-1
    hi = np.ceil(uv.max(axis=0)).astype(int)+2
    u,v = np.meshgrid(np.arange(lo[0],hi[0]),np.arange(lo[1],hi[1]),indexing='ij')
    lattice = np.column_stack((u.ravel(),v.ravel()))
    centers = ((lattice+shift)*PITCH)@rotation + anchor
    extent = half_extent(angle)
    in_box = ((centers>=extent)&(centers<=box-extent)).all(axis=1)
    centers = centers[in_box]
    centers = centers[tree.query(centers)[0]<=radius]
    return np.column_stack((centers,np.full(len(centers),angle)))


def corridor_sites(pose, bands, tangencies, box, tree, radius, rng):
    # Retain row phases seen on both sides of the band and extend its tilted lattice.
    upright = pose[abs(pose[:,2])<.025,:2]
    phases = Counter(map(tuple,np.round(upright % 1,2))).most_common(4)
    for phase in [(0.5,0.5),(box-.5,box-.5),*(p for p,_ in phases)]:
        yield narrow_grid(np.asarray(phase),0.,box,tree,radius,[0.,0.])
    for band in bands:
        marks = np.rint(band[:,2]/.022).astype(int)
        for mark,_ in Counter(marks).most_common(2):
            same = band[marks==mark]
            angle = np.median(same[:,2])
            middle = same[:,:2].mean(axis=0)
            anchor = same[np.argmin(np.sum((same[:,:2]-middle)**2,axis=1)),:2]
            for step in (0,-1,1):
                increments = ([0.,0.],[-.17,.13],[.16,-.19]) if step==0 else ([0.,0.],)
                for shift in increments:
                    yield narrow_grid(anchor,angle + step*.019,box,tree,radius,shift)
    if tangencies:
        locations = junctions(pose,box,2)
        for seed in locations:
            if tree.query(seed[:2])[0]>radius+1:
                continue
            sample = pose[np.linalg.norm(pose[:,:2]-seed[:2],axis=1)<4.0,2]
            selected = rng.choice(sample,size=min(len(sample),4),replace=False)
            angles = np.unique(np.r_[0.,np.round(selected,3)])
            yield from centers_at_contacts(pose,seed[:2],2.2,box,angles)


def solve(req):
    n, tag, box, width, slack, pose, bands, route, pool, limit, seconds, seed = req
    rng = np.random.default_rng(seed)
    tree = cKDTree(route)
    moving = tree.query(pose[:,:2])[0] <= width
    local,fixed = pose[moving],pose[~moving]
    if len(local)<2 or not len(fixed):
        return (n,tag,box,width,slack,len(local),0,0,'invalid_mask',0.,0.),None
    # The predecessor must remain a witness before asking SAT for one extra square.
    a,b = cKDTree(pose[:,:2]).query_pairs(1.415,output_type='ndarray').T
    if collides(pose[a],pose[b]).any():
        raise ValueError(f'n={n}: predecessor lost clearance during recentering')
    options = [local, pool[tree.query(pool[:,:2])[0]<=width]]
    options.extend(corridor_sites(pose,bands,not slack,box,tree,width,rng))
    candidates = np.vstack(options)
    extent = half_extent(candidates[:,2,None])
    keep = ((candidates[:,:2]>=extent)&(candidates[:,:2]<=box-extent)).all(axis=1)
    candidates = candidates[keep]
    candidates = candidates[tree.query(candidates[:,:2])[0]<=width]
    _,indices = np.unique(np.round(candidates,8),axis=0,return_index=True)
    candidates = candidates[np.sort(indices)]
    candidates = candidates[vacant(candidates,fixed,margin=MARGIN-slack)]
    if len(candidates)<len(local)+1:
        return (n,tag,box,width,slack,len(local),len(candidates),0,'too_few_sites',0.,0.),None
    candidates = cap_sites(candidates,local,max(limit,len(local)+32),rng,diverse=True)
    a,b = cKDTree(candidates[:,:2]).query_pairs(1.415,output_type='ndarray').T
    blocked = collides(candidates[a],candidates[b])
    result,status,cliques,setup,elapsed = select(candidates,local,a[blocked],b[blocked],len(local)+1,seconds)
    row = n,tag,box,width,slack,len(local),len(candidates),cliques,status,setup,elapsed
    return row,np.vstack((fixed,result)) if result is not None else None


def shifted_pool(donors, original, box):
    batches = []
    for donor in donors:
        candidate,_ = sites(donor,box,True)
        phase = phase_alignment(original,candidate)
        for shift in (np.zeros(2),phase):
            moved = candidate.copy()
            moved[:,:2] += shift
            batches.append(moved)
    return np.vstack(batches)


def run(args):
    _,lengths,layouts = reference()
    predecessors = dict(groups(ROOT/'predecessors.csv'))
    specs = {int(row['n']):row for row in targets()}
    jobs = []
    for n,row in specs.items():
        goal = float(row['published_side'])
        donors = [np.asarray(layouts[m],dtype=float) for m in sources(n,goal,layouts,lengths,args.donors)]
        for expansion,slack in ((-3e-7, 0.),(.008,.018)):
            box = goal + expansion
            pose = np.asarray(predecessors[n-1],dtype=float)
            pose[:,:2] *= PITCH
            pose = recenter(pose,box)
            bands = components(pose)
            pool = shifted_pool(donors,pose,box)
            profiles = [(f'band_{i}',[band],band[:,:2]) for i,band in enumerate(bands[:2])]
            if len(bands)>1:
                profiles.append(('joined',bands[:2],join_components(bands[:2])))
            for tag,group,route in profiles:
                for width in args.widths:
                    jobs.append((n,tag,box,width,slack,pose,group,route,pool,args.sites,args.seconds,
                                 n*3037+len(jobs)*1931))
    if not jobs:
        raise RuntimeError('No connected tilted bands found')
    args.output.mkdir(parents=True,exist_ok=False)
    seeds = args.output/'seeds'
    seeds.mkdir()
    tally = Counter()
    winners = {}
    sides = {n:Decimal(row['incumbent_side']) for n,row in specs.items()}
    verified = []
    native = Pressure(args.library.resolve())
    with ProcessPoolExecutor(max_workers=args.workers) as pool, \
            (args.output/'trials.csv').open('x',encoding='utf-8',newline='') as file:
        writer = csv.writer(file,lineterminator='\n')
        writer.writerow(('n','corridor','box','radius','interface_slack','released','sites','cliques',
                         'status','setup_seconds','solve_seconds'))
        pending = [pool.submit(solve,job) for job in jobs]
        for done,future in enumerate(as_completed(pending),1):
            row,pose = future.result()
            n,tag,box,_,slack = row[:5]
            tally[row[8]] += 1
            writer.writerow(row)
            file.flush()
            if pose is not None:
                rows = list(decimal_rows(pose))
                save_candidates(seeds/f'n{n}_{done:03d}.csv',{n:rows})
                candidates = [('as joined',pose)]
                if slack:
                    goal = float(specs[n]['published_side'])
                    relaxed = native.repair(pose,box,550)
                    candidates += [('relaxed',relaxed),('refit',native.repair(relaxed,goal,950))]
                for stage,candidate in candidates:
                    length,safe = float_side(candidate)
                    if safe is None or length>float(sides[n])+.03:
                        continue
                    coords = list(decimal_rows(safe))
                    checks = evaluate_transports(n,coords)
                    verified.append({'n':n,'corridor':tag,'job':done,'stage':stage,'checks':checks})
                    values = [checks[k]['side'] for k in ('decimal','float64_round_trip')]
                    if all(values) and max(map(Decimal,values))<sides[n]:
                        sides[n] = max(map(Decimal,values))
                        winners[n] = coords
                        save_candidates(args.output/'verified_improvements.csv',winners)
                        print(f'n={n}: v20 and round trip accept side {sides[n]}',flush=True)
            if done%5==0 or done==len(jobs):
                print(f'Finished {done}/{len(jobs)} corridor solves',flush=True)
    result = {'trials':len(jobs),'statuses':dict(tally),'v20_checks':verified,
              'best_side':{n:str(side) for n,side in sides.items()}}
    (args.output/'result.json').write_text(json.dumps(result,indent=2)+'\n',encoding='utf-8')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output',type=Path)
    parser.add_argument('--library',type=Path,default=Path('autoresearch/temp1/pressure.dll'))
    parser.add_argument('--workers',type=int,default=4)
    parser.add_argument('--seconds',type=float,default=6.)
    parser.add_argument('--donors',type=int,default=3)
    parser.add_argument('--sites',type=int,default=2400)
    parser.add_argument('--widths',type=float,nargs='+',default=(1.35,2.1))
    args=parser.parse_args()
    if min(args.workers,args.seconds,args.donors,args.sites,*args.widths)<=0:
        parser.error('Positive search budgets are required')
    run(args)
