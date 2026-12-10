"""Expand a smaller donor across two movable seams and choose compatible seats."""

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from decimal import Decimal
from itertools import product
import json
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree

from local_patch import MARGIN, collides
from autoresearch.common.geometry import groups, save_candidates
from autoresearch.common.polish import add_clearance, half_extent, normalize, spans
from autoresearch.temp2.packing_sat import select
from autoresearch.temp5.joint_seams import reduce_graph
from autoresearch.temp5.perimeter_reselect import measurement
from autoresearch.temp5.refit import refine
from autoresearch.temp5.setup import ROOT, targets
from autoresearch.temp5.weld_check import verify


PITCH = 1.+1e-8
PAD = 3e-8


def donor_layers(donor, cut, shift, width, flex):
    layers = []
    for right,upper in product((False,True),repeat=2):
        flags = np.asarray([right,upper])
        delta = donor[:,:2]-cut
        allowed = (np.where(flags,delta,-delta)>=-width).all(axis=1)
        placed = donor[allowed]+np.r_[shift*flags,0.]
        layers.append(placed)
        if flex:
            for axis in (0,1):
                near = placed[abs(delta[allowed,axis])<width+.52]
                step = np.zeros(3)
                step[axis] = flex
                layers.extend((near-step,near+step))
    return layers


def seam_layers(box, cut, shift, wide, tilted, anchor_walls):
    layers = []
    for axis in (0,1):
        for angle in ((0.,-.13,.13) if tilted else (0.,)):
            half = float(half_extent(angle))+PAD
            length = box-2*half
            along = half + np.arange(int(length/PITCH)+1)*PITCH
            remainder = box-half-along[-1]
            lateral = np.linspace(cut[axis]+.50-wide,cut[axis]+shift[axis]-.50+wide,5)
            if anchor_walls:
                # At an exterior cut the first or last rail may lie exactly against the wall.
                ends = np.array([half,box-half])
                lo,hi = sorted(lateral[[0,-1]])
                lateral = np.r_[lateral,ends[(ends>=lo)&(ends<=hi)],np.clip(lateral,half,box-half)]
            for phase in (0.,.5,1.):
                xy = np.stack(np.meshgrid(lateral,along+phase*remainder),axis=-1).reshape(-1,2)
                if axis==1:
                    xy = xy[:,::-1]
                layers.append(np.column_stack((xy,np.full(len(xy),angle))))
    return layers


def candidates(donor, box, cut, shift, width, tilted, anchor_walls=True, flex=0.):
    poses = np.vstack(donor_layers(donor,cut,shift,width,flex)+seam_layers(box,cut,shift,width,tilted,anchor_walls))
    extent = half_extent(poses[:,2,None])+PAD
    valid = ((poses[:,:2]>=extent)&(poses[:,:2]<=box-extent)).all(axis=1)
    poses = poses[valid]
    _,ids = np.unique(np.round(poses,8),axis=0,return_index=True)
    return poses[np.sort(ids)]


def select_layout(sites, n, slack, seconds, allow_partial=True):
    pairs = cKDTree(sites[:,:2]).query_pairs(1.415,output_type='ndarray')
    i,j = pairs.T
    edges = pairs[collides(sites[i],sites[j],margin=MARGIN-slack)]
    forced,remain,edges_reduced,_ = reduce_graph(len(sites),edges)
    upper = len(forced)+len(remain)
    calls = 0
    # Scaling the centers alone keeps the shared spatial clique cover valid with slack.
    # Each allowed pair still needs a center distance of at least one minus the slack.
    scale = np.array([1.-slack,1.-slack,1.])
    for count in (n,n-1) if allow_partial else (n,):
        needed = count-len(forced)
        if needed<=0:
            return sites[forced[:count]],'forced',len(edges),len(remain),upper,calls
        if len(remain)<needed:
            upper = len(forced)+len(remain)
            status = 'reduction_bound'
            continue
        originals = np.empty((0,3))
        seconds_here = seconds if count==n else min(1.5,seconds)
        chosen,status,bound,*_ = select(sites[remain]/scale,originals,*edges_reduced.T,needed,seconds_here)
        upper = min(upper,len(forced)+bound)
        calls += 1
        if chosen is not None:
            pose = np.vstack((sites[forced],chosen*scale))
            return pose,status,len(edges),len(remain),upper,calls
        if status=='unsat':
            upper = min(upper,count-1)
    return None,status,len(edges),len(remain),upper,calls


def evaluate(job):
    index,n,m,box,core,cut,shift,width,tilted,slack,seconds,anchor_walls,flex = job
    sites = candidates(core,box,cut,shift,width,tilted,anchor_walls,flex)
    pose,status,edges,kernel,upper,calls = select_layout(sites,n,slack,seconds,allow_partial=slack==0.)
    if pose is None:
        count,side,overlap = 0,None,None
    else:
        overlap,_,_ = measurement(pose)
        if overlap>slack+1e-8:
            raise RuntimeError(f'Placement exceeds the selected overlap cap: {overlap}')
        count,side = len(pose),float(max(spans(pose)))
    row = dict(index=index,n=n,donor=m,box=box,x=float(cut[0]),y=float(cut[1]),
               shift_x=float(shift[0]),shift_y=float(shift[1]),width=width,tilted=tilted,slack=slack,
               anchored=anchor_walls,flex=flex,
               sites=len(sites),edges=edges,kernel=kernel,upper=upper,calls=calls,status=status,
               count=count,side=side,overlap=overlap)
    return row,pose


def controls():
    pose = np.array([[.5+x*PITCH,.5+y*PITCH,0.] for x,y in product(range(4),repeat=2)])
    pose += [2*PAD,2*PAD,0.]
    sites = candidates(pose,5.00001,np.array([2.,2.]),np.array([PITCH,PITCH]),.55,False)
    packed,*_ = select_layout(sites,25,0.,4.)
    assert packed is not None and len(packed)==25 and measurement(packed)[0]<1e-10
    sites = candidates(pose,5.00001,np.array([-.08,-.08]),np.array([PITCH,PITCH]),.36,False)
    packed,*_ = select_layout(sites,25,0.,4.)
    assert packed is not None and len(packed)==25 and measurement(packed)[0]<1e-10
    spacing = .94/np.sqrt(2)
    almost = np.array([[1.,1.,np.pi/4],[1.+spacing,1.+spacing,np.pi/4]])
    assert select_layout(almost,2,.07,2.,False)[0] is not None
    assert select_layout(almost,2,.05,2.,False)[0] is None


def jobs_for(args,specs):
    donors = {
        456: (414,415,375,376),
        738: (684,685,633,634),
        794: (737,738,739,684,685,686),
    }
    ids = {m for n in args.sizes for m in donors[n]}
    sources = {}
    for path in args.sources:
        for m,rows in groups(path):
            if m not in ids:
                continue
            safe = add_clearance(normalize(np.asarray(rows,dtype=float)))
            if safe is not None and (m not in sources or max(spans(safe))<max(spans(sources[m]))):
                sources[m] = safe+np.array([2*PAD,2*PAD,0.])
    index = 0
    for n in args.sizes:
        target = float(specs[n]['published_side'])
        for m in donors[n]:
            if m not in sources:
                continue
            donor = sources[m]
            span = spans(donor)
            strips = int(target)-int(max(span))
            box = target+args.wider
            shift = box-span-5*PAD
            if strips<1 or np.min(shift)<strips-args.shortage:
                continue
            cuts = [(-.08,-.08),(span[0]+.08,span[1]+.08),(-.08,span[1]+.08),(span[0]+.08,-.08)]
            factors = (.23,.49,.74) if args.interior else (.46,)
            cuts.extend(tuple(span*np.asarray(frac)) for frac in product(factors,repeat=2))
            for cut in cuts:
                for width in args.widths:
                    for slack in args.slack:
                        yield (index,n,m,box,donor,np.asarray(cut),shift,width,args.tilted,slack,
                               args.seconds,not args.unanchored,args.flex)
                        index += 1


def run(args):
    controls()
    specs = {int(row['n']):row for row in targets()}
    jobs = list(jobs_for(args,specs))
    if not jobs:
        raise ValueError('No donor fits the expansion envelope')
    args.output.mkdir(parents=True,exist_ok=False)
    offers = []
    with ProcessPoolExecutor(max_workers=args.workers) as pool, (args.output/'trials.jsonl').open('x') as log:
        pending = [pool.submit(evaluate,job) for job in jobs]
        for done,future in enumerate(as_completed(pending),1):
            row,pose = future.result()
            log.write(json.dumps(row)+'\n')
            log.flush()
            if pose is not None:
                offers.append((row,pose))
            if done%12==0 or row['count']==row['n'] or done==len(jobs):
                print(f"{done}/{len(jobs)} n={row['n']} donor={row['donor']} "
                      f"cap={row['slack']} status={row['status']} count={row['count']}",flush=True)
        np.savez_compressed(args.output/'witnesses.npz',
                            **{f"n{row['n']}_{row['index']}":pose for row,pose in offers})
        verified = []
        gains = {}
        refit_jobs = []
        for n in args.sizes:
            exact = sorted((item for item in offers if item[0]['n']==n and item[0]['slack']==0.),
                           key=lambda item:(-item[0]['count'],item[0]['side'],item[0]['index']))
            soft = sorted((item for item in offers if item[0]['n']==n and item[0]['slack']>0.),
                          key=lambda item:(item[0]['overlap'],item[0]['side'],item[0]['index']))
            for row,pose in exact[:args.finalists]:
                result = pool.submit(verify,(n,str(row['index']),pose))
                refit_jobs.append((row,'strict',result))
            for row,pose in soft[:args.finalists]:
                target,incumbent = (float(specs[n][key]) for key in ('published_side','incumbent_side'))
                result = pool.submit(refine,args.library,(n,'growing_seams',row['index']),pose,target,incumbent)
                refit_jobs.append((row,'repair',result))
        for row,mode,future in refit_jobs:
            n = row['n']
            if mode=='strict':
                _,_,count,coords,checks,side = future.result()
                refit = None
            else:
                refit,safe,_ = future.result()
                if safe is not None:
                    _,_,count,coords,checks,side = verify((n,str(row['index']),safe))
                else:
                    count,coords,checks,side = n,None,{},None
                refit = [None if isinstance(value,float) and not np.isfinite(value) else value for value in refit]
            verified.append(dict(trial=row,refit=refit,checks=checks,side=str(side) if side else None))
            if side is None:
                continue
            save_candidates(args.output/f"verified_{n}_{row['index']}.csv",{count:coords})
            if count==n and side<Decimal(specs[n]['incumbent_side']) and (n not in gains or side<gains[n][0]):
                gains[n] = (side,coords)
        if gains:
            save_candidates(args.output/'verified_improvements.csv',{n:value[1] for n,value in gains.items()})
        (args.output/'result.json').write_text(json.dumps(verified,indent=2)+'\n',encoding='utf-8')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output',type=Path,nargs='?')
    parser.add_argument('--check',action='store_true')
    parser.add_argument('--sizes',nargs='+',type=int,choices=(456,738,794),default=(456,738,794))
    parser.add_argument('--sources',nargs='+',type=Path,default=(ROOT/'dec10_public/evgen.download',
                                                               ROOT/'public_refresh/hopper_latest.csv'))
    parser.add_argument('--workers',type=int,default=4)
    parser.add_argument('--seconds',type=float,default=2.5)
    parser.add_argument('--slack',type=float,nargs='+',default=(0.,.03))
    parser.add_argument('--wider',type=float,default=0.)
    parser.add_argument('--shortage',type=float,default=.035)
    parser.add_argument('--widths',type=float,nargs='+',default=(.42,.78))
    parser.add_argument('--tilted',action='store_true')
    parser.add_argument('--interior',action='store_true')
    parser.add_argument('--unanchored',action='store_true')
    parser.add_argument('--flex',type=float,default=0.)
    parser.add_argument('--finalists',type=int,default=2)
    parser.add_argument('--library',type=Path,default=Path('autoresearch/temp1/pressure.dll'))
    args = parser.parse_args()
    if args.check:
        controls()
        print('Grid expansion and rotated soft-conflict controls passed.')
    else:
        if args.output is None:
            parser.error('an output directory is required')
        if not all(0. <= cap < 1. for cap in args.slack) or args.flex < 0. or min(args.widths) <= 0.:
            parser.error('slack must be in [0, 1), flexibility nonnegative, and widths positive')
        run(args)
