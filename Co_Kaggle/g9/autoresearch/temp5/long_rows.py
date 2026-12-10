"""Transfer insertion room along whole rows of near-touching unit squares."""

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from decimal import Decimal
import json
from pathlib import Path
from time import perf_counter
from types import SimpleNamespace

import numpy as np
from scipy.spatial import cKDTree

from autoresearch.common.geometry import groups, save_candidates
from autoresearch.common.polish import CLEARANCE, decimal_rows, half_extent, pair_geometry, spans
from autoresearch.temp2.search_gpu import recenter
from autoresearch.temp4.tighten_roundtrip import evaluate_transports
from autoresearch.temp5.insertion_disjunction import InsertionMIP, blockers, close, controls, donor_jobs, orientations, residual
from autoresearch.temp5.refit import float_side
from autoresearch.temp5.setup import ROOT, targets


def along_rows(pose,angle):
    unit = np.array([np.cos(angle),np.sin(angle)])
    normal = np.array([-unit[1],unit[0]])
    angle_gap = abs((pose[:,2]-angle+np.pi/4)%(np.pi/2)-np.pi/4)
    candidates = cKDTree(pose[:,:2]).query_pairs(1.16,output_type='ndarray')
    a,b = candidates.T
    offset = pose[b,:2]-pose[a,:2]
    run = offset@unit
    cross = offset@normal
    connected = ((angle_gap[a]<.044)&(angle_gap[b]<.044)&(abs(run)>.975)&(abs(run)<1.122)&(abs(cross)<.06))
    a,b,run,cross = [arr[connected] for arr in (a,b,run,cross)]
    left = np.where(run>0.,a,b)
    right = np.where(run>0.,b,a)
    loss = abs(abs(run)-1.)+2.*abs(cross)
    following = np.full(len(pose),-1)
    previous = np.full(len(pose),-1)
    for k in np.argsort(loss,kind='stable'):
        lo,hi = left[k],right[k]
        if following[lo]<0 and previous[hi]<0:
            following[lo] = hi
            previous[hi] = lo
    for head in np.flatnonzero((previous<0)&(following>=0)):
        row = []
        while head>=0:
            row.append(head)
            head = following[head]
        yield np.asarray(row,dtype=int)


def row_groups(rows,near,segment,cut):
    for row in rows:
        for offset in range(-cut,len(row),segment):
            members = row[max(0,offset):offset+segment]
            # The central cavity retains individual freedom to change contact partners.
            remain = members[~near[members]]
            if len(remain)>1:
                yield remain


def center_seed(pose,point,size,box,anchor_lower=False):
    state = np.vstack((pose,point))
    extent = half_extent(state[:,2,None])
    extent[-1] *= size
    lo = (state[:,:2]-extent).min(axis=0)
    hi = (state[:,:2]+extent).max(axis=0)
    margin = max(0.,min(1.25e-7,(box-max(hi-lo))/(4.*box)))
    state[:,:2] = (state[:,:2]-(hi+lo)/2)*(1.+margin)+box/2
    if anchor_lower:
        state[:,:2] -= (state[:,:2]-extent).min(axis=0)-2e-10
    return state[:-1],state[-1]


def far_end(pose,point,box,rows,axis):
    endpoints = [int(edge) for row in rows for edge in (row[0],row[-1])]
    if not endpoints:
        return []
    coords = pose[endpoints,:2]
    delta = coords-point[:2]
    side = np.array([-np.sin(axis),np.cos(axis)])
    dist = np.linalg.norm(delta,axis=1)
    score = dist-3.*abs(delta@side)
    candidates = np.flatnonzero(dist>box/3.)
    return [coords[candidates[np.argmax(score[candidates])]]] if len(candidates) else []


def train_controls():
    line = np.array([(i+.54,j+.56,0.) for j in range(3) for i in range(5)])
    horizontal = list(along_rows(line,0.))
    vertical = list(along_rows(line,np.pi/2))
    assert [len(row) for row in horizontal]==[5]*3 and [len(row) for row in vertical]==[3]*5
    near = np.zeros(len(line),dtype=bool)
    near[2] = True
    chunks = list(row_groups(horizontal,near,3,1))
    assert 2 not in np.concatenate(chunks) and len(np.unique(np.concatenate(chunks)))==sum(map(len,chunks))
    pose = np.array([[.54,.50,0.],[1.56,.50,0.],[2.43,.50,0.]])
    model = InsertionMIP(pose,2.92,[[.12,0.],[.12,0.],[.10,.10]],rigid_groups=[[0,1]])
    outcome,returned = model.solve(3.)
    assert outcome is not None and outcome.status==0
    np.testing.assert_allclose(returned[:2,1],pose[:2,1],atol=1e-14,rtol=0.)
    np.testing.assert_allclose(outcome.x[model.size_index],.90,atol=1e-7,rtol=0.)
    model = InsertionMIP(pose,3.14,[[.15,0.],[.15,0.],[.15,0.]],rigid_groups=[[0,1]],size_floor=1.,min_box=2.95)
    outcome,returned = model.solve(3.)
    assert outcome is not None and outcome.status==0
    side = outcome.x[model.box_index]
    np.testing.assert_allclose(side,3.02+CLEARANCE,atol=1e-8,rtol=0.)
    assert residual(returned,side,1.)<1e-8
    square = np.vstack([line[:2],line[5:7],[3.1,.56,0.]])
    model = InsertionMIP(square,3.6,np.full((5,2),.24),axis_groups=[(0,[0,1]),(1,[0,2])])
    outcome,returned = model.solve(3.)
    assert outcome is not None and outcome.status==0
    change = returned[:,:2]-square[:,:2]
    np.testing.assert_allclose((change[0,0],change[0,1]),(change[1,0],change[2,1]),atol=1e-13,rtol=0.)
    assert residual(returned,3.6,float(outcome.x[model.size_index]))<1e-8
    square[0,2] = .19
    part,new = center_seed(square[:-1],square[-1],1.,4.)
    np.testing.assert_array_equal(part[:,2],square[:-1,2])
    assert new[2]==square[-1,2]
    part,new = center_seed(square[:-1],square[-1],1.,4.,anchor_lower=True)
    edges = part[:,:2]-half_extent(part[:,2,None])
    np.testing.assert_allclose(edges.min(axis=0),2e-10,atol=1e-14,rtol=0.)
    np.testing.assert_array_equal(far_end(line,line[0],5.3,horizontal,0.)[0],line[4,:2])


def train_trial(job):
    n,index,source,pose,site,box,axis,segment,mode,seconds,flexible,minimum_box,crossed,far_pocket,gap = job
    timer = perf_counter()
    initial,point = site
    pose,point = center_seed(pose,point,1. if minimum_box is not None else initial,box,
                            anchor_lower=minimum_box is not None)
    distance = np.linalg.norm(pose[:,:2]-point[:2],axis=1)
    extended = list(along_rows(pose,axis))
    extra = far_end(pose,point,box,extended,axis) if far_pocket else []
    for anchor in extra:
        distance = np.minimum(distance,np.linalg.norm(pose[:,:2]-anchor,axis=1))
    nearby = distance<=(2.45 if mode==0 else 3.1)
    groups = list(row_groups(extended,nearby,segment,index%max(1,segment//2)))
    axis_groups = []
    limits = np.full((n,2),.045 if minimum_box is not None else 0.)
    longitudinal,across = (.66,.20) if mode==0 else (.86,.34)
    if groups:
        ids = np.concatenate(groups)
        limits[ids,:] = (longitudinal,across) if abs(np.cos(axis))>.99 else (
            (across,longitudinal) if abs(np.sin(axis))>.99 else (.42,.42))
    if crossed:
        orthogonal = list(along_rows(pose,np.pi/2))
        columns = list(row_groups(orthogonal,nearby,segment,(index+1)%max(1,segment//2)))
        for dim,collections in ((0,groups),(1,columns)):
            for chain in collections:
                limits[chain,dim] = longitudinal
                axis_groups.append((dim,chain))
        extended += orthogonal
        groups = []
    limits[:-1][nearby] = .41 if mode==0 else .60
    limits[-1] = .81 if mode==0 else 1.15
    pose = np.vstack([pose,point])
    movable = limits.max(axis=1)
    if mode:
        local = movable.copy()
        local[:-1][~nearby] = 0.
        limits[blockers(pose,.98,local,2)] = 1.20
    tied = {int(tile) for group in [*groups,*(g for _,g in axis_groups)] for tile in group}
    palette = orientations(pose,initial,movable) if flexible else {}
    palette = {tile:options for tile,options in palette.items() if tile not in tied}
    model = InsertionMIP(pose,box,limits,palette,rigid_groups=groups,fixed_outer=(2.45 if mode==0 else 3.1),
                         size_floor=1. if minimum_box is not None else .22,min_box=minimum_box,axis_groups=axis_groups,
                         extra_centers=extra,gap=gap)
    warm = 1. if minimum_box is not None else (max(.22,initial-6e-6) if initial>.23 else None)
    fit,returned = model.solve(seconds,initial_size=warm)
    size = float(fit.x[model.size_index]) if returned is not None else None
    fitted_box = float(fit.x[model.box_index]) if returned is not None and model.box_index is not None else box
    error = residual(returned,fitted_box,size) if returned is not None else None
    bound = getattr(fit,'mip_dual_bound',None)
    info = dict(n=n,index=index,source=source,mode=mode,axis=float(axis),segment=segment,initial=float(initial),
                size=size,residual=error,fitted_box=fitted_box,variable_box=minimum_box is not None,
                bound=float(bound) if bound is not None and np.isfinite(bound) else None,
                branch_nodes=getattr(fit,'mip_node_count',None),status=fit.status if fit is not None else 'pruned',
                warm_start=fit.get('warm_start',False) if fit is not None else False,helper_sizes=[],debt=0.,
                movable=len(model.active),translation_variables=model.size_index,held_contacts=model.held,crossed=crossed,
                far_pocket=extra[0].tolist() if extra else None,separation_margin=gap,
                row_count=len(extended),joined_tiles=len(tied),longest_row=max(map(len,extended),default=0),
                longest_group=max(map(len,groups),default=0),disjunctions=model.groups,seconds=perf_counter()-timer)
    return info,returned


def partial_jobs(args,specs):
    options = SimpleNamespace(only_extra=args.only_extra,extra_donors=args.extra_donors,profiles=[0],
                              band_turns=[],sites=args.sites,seconds=args.seconds,angles=False,helpers=0,fixed_outer=0.)
    index = 0
    if not args.checkpoints:
        starts = ((n,label,base,site,box) for n,_,label,base,site,box,*_ in donor_jobs(options,specs))
    else:
        starts = checkpoint_starts(args,specs)
    for n,label,base,site,box in starts:
        for axis in [0.] if args.crossed else args.axes:
            for segment in args.segments:
                for mode in args.profiles:
                    yield (n,index,label,base,site,box,np.deg2rad(axis),segment,mode,args.seconds,args.angles,None,
                           args.crossed,args.far_pocket,args.gap)
                    index += 1


def checkpoint_starts(args,specs):
    seeds = {n:[] for n in specs}
    for path in args.checkpoints:
        with (path.parent/'trials.jsonl').open(encoding='utf-8') as stream:
            details = {r['index']:r for r in map(json.loads,stream)}
        with np.load(path) as arrays:
            for key in arrays.files:
                _,count,slot = key.split('_')
                n = int(count)
                if n in seeds:
                    metadata = details[int(slot)]
                    seeds[n].append((metadata['size'],str(path.parent.name),int(slot),arrays[key]))
    for n,choices in seeds.items():
        box = float(specs[n]['published_side'])-6e-7
        for size,source,slot,pose in sorted(choices,key=lambda record:(-record[0],record[1],record[2]))[:args.sites]:
            if residual(pose,box,size)>4e-8:
                raise ValueError(f'Checkpoint {source} has an invalid part of n={n}')
            yield n,f'{source}_{slot}',pose[:-1],(size,pose[-1]),box


def full_jobs(args,specs):
    index = 0
    paths = args.extra_donors if args.only_extra else [ROOT/'incumbent.csv',*args.extra_donors]
    for path in paths:
        for n,coords in groups(path):
            if n not in specs:
                continue
            data = specs[n]
            pose = np.asarray(coords,dtype=float)
            box = max(float(data['incumbent_side']),float(max(spans(pose))))+.008
            pose = recenter(pose,box)
            i,j,*_,dot,relative,support = pair_geometry(pose,1.52)
            gap = np.maximum(0.,abs(dot).max(axis=1)-support)
            weight = np.maximum(0.,1.-gap/.07)*(1.+2.*abs(np.sin(2.*relative)))
            contacts = np.bincount(np.r_[i,j],weights=np.tile(weight,2),minlength=n)
            boundary = np.min(np.minimum(pose[:,:2],box-pose[:,:2])-half_extent(pose[:,2,None]),axis=1)
            selected = []
            for tile in np.argsort(-(contacts+1.5*np.exp(-boundary)),kind='stable'):
                if all(np.linalg.norm(pose[tile,:2]-pose[old,:2])>2.6 for old in selected):
                    selected.append(int(tile))
                if len(selected)==args.sites:
                    break
            for tile in selected:
                for axis in [0.] if args.crossed else args.axes:
                    for segment in args.segments:
                        for mode in args.profiles:
                            yield (n,index,f'{path.stem}_{tile}',np.delete(pose,tile,axis=0),(1.,pose[tile]),box,
                                   np.deg2rad(axis),segment,mode,args.seconds,args.angles,float(data['published_side'])-6e-7,
                                   args.crossed,args.far_pocket,args.gap)
                            index += 1


def run(args):
    controls()
    train_controls()
    specs = {int(r['n']):r for r in targets() if int(r['n']) in args.sizes}
    sizes = {n:float(row['published_side'])-6e-7 for n,row in specs.items()}
    best = {n:Decimal(row['incumbent_side']) for n,row in specs.items()}
    library = (ROOT/'grow_energy.dll').resolve()
    jobs = list((full_jobs if args.full else partial_jobs)(args,specs))
    missing = specs.keys()-{job[0] for job in jobs}
    if missing:
        raise ValueError(f'Provide starting layouts with any cavities for sizes {sorted(missing)}')
    args.output.mkdir(parents=True,exist_ok=False)
    rows = []
    verified = []
    winners = {}
    with ProcessPoolExecutor(max_workers=args.workers) as pool, \
            (args.output/'trials.jsonl').open('x',encoding='utf-8') as journal:
        tasks = [pool.submit(train_trial,job) for job in jobs]
        for k,future in enumerate(as_completed(tasks),1):
            info,pose = future.result()
            journal.write(json.dumps(info)+'\n')
            journal.flush()
            if pose is not None and info['residual']<=4e-8:
                rows.append((info,pose))
            if k%8==0 or k==len(tasks):
                print(f'Screened {k}/{len(tasks)} whole-row assignments',flush=True)
        finalists = []
        for n in specs:
            found = sorted((r for r in rows if r[0]['n']==n),key=lambda r:(-r[0]['size'],r[0]['fitted_box'],r[0]['index']))
            finalists.extend(found[:args.finalists])
        np.savez_compressed(args.output/'partial_witnesses.npz',**{
            f"case_{row['n']}_{row['index']}":pose for row,pose in finalists})
        refs = []
        for row,pose in finalists:
            n,index = row['n'],row['index']
            if row['size']>=1.-2e-8:
                _,safe = float_side(pose)
                coords = list(decimal_rows(safe)) if safe is not None else None
                checks = evaluate_transports(n,coords) if coords else None
                verified.append(dict(n=n,index=index,source=row['source'],mode='direct',checks=checks))
                if checks and all(c['side'] for c in checks.values()):
                    side = max(Decimal(c['side']) for c in checks.values())
                    save_candidates(args.output/f'closest_{n}_{index}_direct.csv',{n:coords})
                    if side<best[n]:
                        best[n] = side
                        winners[n] = coords
                        save_candidates(args.output/'verified_improvements.csv',winners)
            for margin in args.margins:
                box = min(row['fitted_box'],float(best[n])-.0001) if args.full else sizes[n]
                headline = row,pose,box,float(best[n]),library,margin,args.tune if margin==args.margins[0] else 0
                refs.append(pool.submit(close,headline))
        for future in as_completed(refs):
            row,margin,trace,coords,checks,error,polish = future.result()
            n,index = row['n'],row['index']
            verified.append(dict(n=n,index=index,source=row['source'],mode='refit',margin=margin,trace=trace,
                                 checks=checks,violation=error,angle_polish=polish))
            if checks and all(c['side'] for c in checks.values()):
                side = max(Decimal(c['side']) for c in checks.values())
                save_candidates(args.output/f'closest_{n}_{index}_{margin:.3f}.csv',{n:coords})
                if side<best[n]:
                    best[n] = side
                    winners[n] = coords
                    save_candidates(args.output/'verified_improvements.csv',winners)
                    print(f'n={n}: v20 accepted {side}',flush=True)
    summary = dict(models=len(jobs),feasible=len(rows),refits=len(refs),checked=verified,
                   largest={n:max((r['size'] for r,_ in rows if r['n']==n),default=None) for n in specs},
                   best={n:str(side) for n,side in best.items()})
    (args.output/'result.json').write_text(json.dumps(summary,indent=2)+'\n',encoding='utf-8')


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output',type=Path)
    parser.add_argument('--sizes',nargs='+',choices=(456,738,794),default=[456,738,794],type=int)
    parser.add_argument('--extra-donors',nargs='*',type=Path,default=[])
    parser.add_argument('--only-extra',action='store_true')
    parser.add_argument('--checkpoints',type=Path,nargs='+',default=[])
    parser.add_argument('--axes',nargs='+',type=float,default=[0.,90.])
    parser.add_argument('--segments',nargs='+',type=int,default=[5,12])
    parser.add_argument('--profiles',nargs='+',choices=(0,1),type=int,default=[0])
    parser.add_argument('--angles',action='store_true')
    parser.add_argument('--full',action='store_true',help='Minimize the box for complete unit-square seed layouts')
    parser.add_argument('--crossed',action='store_true',help='Share horizontal row motion and vertical column motion independently')
    parser.add_argument('--far-pocket',action='store_true',help='Release a second region at the far end of a detected row')
    parser.add_argument('--sites',type=int,default=3)
    parser.add_argument('--seconds',type=float,default=6.)
    parser.add_argument('--finalists',type=int,default=3)
    parser.add_argument('--margins',nargs='+',type=float,default=[0.,.025])
    parser.add_argument('--tune',type=int,default=9)
    parser.add_argument('--gap',type=float,default=CLEARANCE)
    parser.add_argument('--workers',type=int,default=4)
    args = parser.parse_args()
    if min(*args.segments,args.sites,args.seconds,args.finalists,args.workers)<1 or min(*args.margins,args.tune,args.gap)<0:
        parser.error('Use positive search budgets and nonnegative margins')
    if args.only_extra and not args.extra_donors:
        parser.error('--only-extra requires --extra-donors')
    if args.checkpoints and (args.full or args.extra_donors):
        parser.error('--checkpoints supplies partial starts instead of built-in or extra donors')
    run(args)
