"""Prepare rigid tilted skeletons and verify packed rows against the pinned targets."""

import argparse
from concurrent.futures import ProcessPoolExecutor
import csv
from decimal import Decimal
import json
from pathlib import Path

import numpy as np

from autoresearch.common.geometry import groups, save_candidates
from autoresearch.common.polish import decimal_rows, half_extent, normalize, pair_geometry, spans
from autoresearch.temp4.tighten_roundtrip import evaluate_transports
from autoresearch.temp5.seam_refill import load
from autoresearch.temp5.setup import ROOT, targets


PUBLISHED_PROFILE = 4*np.sqrt(2)-5
ROOM = 4e-9


def extent(pose):
    half = half_extent(pose[:,2,None])
    return (pose[:,:2]-half).min(axis=0),(pose[:,:2]+half).max(axis=0)


def feasible(pose,box):
    low,high = extent(pose)
    if min(low)<0. or max(high)>box:
        return False
    _,_,_,_,_,_,dot,_,support = pair_geometry(pose,1.42)
    return bool(np.all(np.max(abs(dot),axis=1)-support>=ROOM*.5))


def stamp(pose):
    digits = np.rint(pose/[.000015,.000015,.000009]).astype(np.int32)
    return digits[np.lexsort(digits.T)].tobytes()


def buffer(pose):
    safe = pose.copy()
    safe[:,:2] *= 1.+8e-9
    return safe


def turn_patch(pose,radians,wall):
    low,high = extent(pose)
    center = (low+high)/2
    c,s = np.cos(radians),np.sin(radians)
    result = pose.copy()
    result[:,:2] = (result[:,:2]-center)@np.array([[c,s],[-s,c]])+center
    result[:,2] += radians
    new_low,new_high = extent(result)
    result[:,:2] += np.where(wall,high-new_high,low-new_low)
    return result


def two_patches(pose):
    side = max(spans(pose))
    tilted = pose[np.abs(pose[:,2])>.25]
    if len(tilted)<35 or np.count_nonzero(np.abs(tilted[:,2])>.69)<.70*len(tilted):
        return []
    x,y = (tilted[:,:2]-side/2).T
    axis = x+y if np.std(x+y)>np.std(x-y) else x-y
    patches = [tilted[axis<0],tilted[axis>=0]]
    if min(map(len,patches))<15:
        return []
    # Each candidate must dock to opposite corner quadrants.
    walls = [p[:,:2].mean(axis=0)>side/2 for p in patches]
    if not np.all(walls[0]!=walls[1]):
        return []
    return list(zip(patches,walls,strict=True))


def corner_skeletons(pose,box,wide):
    patches = two_patches(pose)
    if not patches:
        return
    side = max(spans(pose))
    gap = box-side-8e-7
    if gap<0:
        return
    rotated = (0.,.0016,-.0016,.007,-.007,.014,-.014) if wide else (0.,.006,-.006)
    translations = ((0.,0.),(.013,0.),(0.,.013),(.08,.08),(.20,0.),(0.,.20))
    phase = (0.,.35,.76) if wide else (0.,.46)
    for angle in rotated:
        for offset in phase:
            for dx,dy in translations:
                for bend in (1.,-1.) if angle else (1.,):
                    result = []
                    for i,(patch,wall) in enumerate(patches):
                        size = turn_patch(patch,angle*(bend if i else 1.),wall)
                        displacement = np.where(wall,gap,0.)
                        displacement += np.where(wall,-1.,1.)*np.array([dx,dy])*(offset if i else 1.)
                        size[:,:2] += displacement+3.1e-7
                        result.append(size)
                    yield np.vstack(result)


def moved_skeletons(pose,box):
    for threshold in (.038,.095,.15):
        raw = pose[abs(pose[:,2])>threshold]
        if not len(raw):
            continue
        for angle in (0.,.003,-.003,.009,-.009):
            turned = turn_patch(raw,angle,np.array([False,False]))
            normalized = normalize(buffer(turned))
            margin = box-spans(normalized)
            if min(margin)<2e-7:
                continue
            for x,y in ((.5,.5),(.1,.1),(.1,.9),(.9,.1),(.9,.9),(.5,.18),(.5,.82),(.18,.5),(.82,.5)):
                temp = normalized.copy()
                temp[:,:2] += np.minimum(margin-2e-8,np.maximum(2e-8,np.asarray([x,y])*margin))
                yield temp


def shifted_donors(pose,box):
    normalized = normalize(buffer(pose))
    margin = box-spans(normalized)
    if min(margin)<2e-7:
        return
    for x,y in ((.5,.5),(.12,.12),(.12,.88),(.88,.12)):
        yield normalized+np.r_[np.asarray([x,y])*margin,0.]


def extended_corners(pose,box,desired):
    original = normalize(buffer(pose))+[2e-8,2e-8,0.]
    _,high = extent(original)
    pitch = 1.+8e-9

    def grid(x,y,w,h,shift=0.,vertical=False):
        xs = x+.5+2e-8+np.arange(int(np.floor((w-4e-8)/pitch)))*pitch
        ys = y+.5+2e-8+np.arange(int(np.floor((h-4e-8)/pitch)))*pitch
        X,Y=np.meshgrid(xs+shift*(not vertical),ys+shift*vertical)
        return np.c_[X.ravel(),Y.ravel(),np.zeros(X.size)]

    for orientation in (False,True):
        donor = original[:,[1,0,2]].copy() if orientation else original
        if orientation:
            donor[:,2] *= -1
        x,y = high[::-1] if orientation else high
        for phase in (0.,.21,.43):
            right = grid(x,0.,box-x,y,phase,True)
            top = grid(0.,y,box,box-y,phase,False)
            candidate = np.vstack((donor,right,top))
            if len(candidate)==desired:
                yield candidate


def prepare(args):
    specs = {int(row['n']):row for row in targets()}
    source = dict(groups(ROOT/'incumbent.csv'))
    prior = dict(groups(ROOT/'predecessors.csv'))
    exacts = []
    for n,rows in groups(args.portfolio):
        if n<120 or n>685:
            continue
        pose = normalize(np.asarray(rows,dtype=float))
        length = max(spans(pose))
        if abs(length-np.floor(length)-PUBLISHED_PROFILE)<.00014 and two_patches(pose):
            exacts.append((n,pose))
    exacts.sort(key=lambda hit:(hit[0]!=633,-(hit[0]-int(max(spans(hit[1])))**2),-hit[0]))
    args.output.mkdir(parents=True,exist_ok=False)
    for n in args.sizes:
        target = float(specs[n]['published_side'])
        pool = [('incumbent',source[n]),('predecessor',prior[n-1])]
        alternate = ROOT/'weld_verification'/f'closest_{n}.csv'
        if alternate.is_file():
            pool.append(('weld_full',next(groups(alternate))[1]))
        if n==794:
            path = ROOT/'weld_search'/'repair_partial_794'/'partial_794.csv'
            pool.append(('weld_partial',next(groups(path))[1]))
        if args.exchange:
            for name in ('refreshed_fractional','refreshed_fault'):
                _,_,candidate = next(load(ROOT/name/f'seeds_{n}.txt'))
                if len(candidate)==n-1:
                    pool.append((name,candidate))
        count = 0
        with (args.output/f'skeletons_{n}.txt').open('x',encoding='ascii',newline='\n') as stream:
            for offset in args.offsets:
                box = target+offset-3e-7
                seen = set()

                def save(label,proposals):
                    count = 0
                    for candidate in proposals:
                        token = stamp(candidate)
                        if token not in seen and feasible(candidate,box):
                            seen.add(token)
                            stream.write(f'{n} {box:.15f} {label}_{count} {len(candidate)}\n')
                            np.savetxt(stream,candidate,fmt='%.17g')
                            count += 1
                        if count>=args.limit:
                            break
                    return count

                for label,rows in pool:
                    if args.exchange and len(rows)!=n-1:
                        continue
                    pose = normalize(np.asarray(rows,dtype=float))
                    choices = shifted_donors(pose,box) if args.exchange else moved_skeletons(pose,box)
                    count += save(label,choices)
                if n==738:
                    for donor,pose in exacts[:args.donors]:
                        choices = extended_corners(pose,box,n-1) if args.exchange else corner_skeletons(buffer(pose),box,args.wide)
                        count += save(f'corners_{donor}',choices)
        description = 'one-short donors' if args.exchange else 'tilted skeletons'
        print(f'n={n}: wrote {count} legal {description}',flush=True)


def verify(job):
    n,box,label,pose = job
    coords = list(decimal_rows(pose))
    checked = evaluate_transports(len(pose),coords)
    sides = [result['side'] for result in checked.values()]
    return (n,box,label,len(pose),coords,checked,max(map(Decimal,sides)) if all(sides) else None)


def review(args):
    specs = {int(r['n']):r for r in targets()}
    jobs = []
    counts = []
    for n in args.sizes:
        with (args.input/f'trials_{n}.csv').open(encoding='ascii',newline='') as file:
            stats = list(csv.DictReader(file))
        counts.append({'n':n,'skeletons':len(stats),'best_count':max(int(r['total']) for r in stats),
                       'rows_evaluated':sum(int(r['levels']) for r in stats),
                       'split_models':sum(int(r['split_models']) for r in stats)})
        selected = sorted(load(args.input/f'seeds_{n}.txt'),key=lambda x:(-len(x[2]),max(spans(x[2]))))
        seen = set()
        for box,label,pose in selected:
            token = stamp(pose)
            if token not in seen:
                seen.add(token)
                jobs.append((n,box,label,pose))
            if len(seen)>=args.limit:
                break
    args.output.mkdir(parents=True,exist_ok=False)
    checks = []
    best = {}
    gains = {}
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for n,box,label,count,coords,result,side in pool.map(verify,jobs):
            checks.append(dict(n=n,count=count,box=box,label=label,checks=result))
            if side is None or ((n,count) in best and best[n,count]<=side):
                continue
            best[n,count]=side
            stem = 'closest' if n==count else 'partial'
            save_candidates(args.output/f'{stem}_{n}_{count}.csv',{count:coords})
            if n==count and side<Decimal(specs[n]['incumbent_side']):
                gains[n]=coords
            print(f'n={n}: verified {count} squares at {side}',flush=True)
    if gains:
        save_candidates(args.output/'verified_improvements.csv',gains)
    (args.output/'result.json').write_text(json.dumps(dict(runs=counts,checked=checks),indent=2)+'\n',encoding='utf-8')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    actions = parser.add_subparsers(dest='action',required=True)
    prep = actions.add_parser('prepare')
    prep.add_argument('output',type=Path)
    prep.add_argument('--sizes',nargs='+',type=int,default=[456,738,794])
    prep.add_argument('--portfolio',type=Path,default=ROOT/'public_refresh/hopper_latest.csv')
    prep.add_argument('--offsets',nargs='+',type=float,default=[0.,.006])
    prep.add_argument('--donors',type=int,default=4)
    prep.add_argument('--limit',type=int,default=38)
    prep.add_argument('--wide',action='store_true')
    prep.add_argument('--exchange',action='store_true')
    fit = actions.add_parser('verify')
    fit.add_argument('input',type=Path)
    fit.add_argument('output',type=Path)
    fit.add_argument('--sizes',nargs='+',type=int,default=[456,738,794])
    fit.add_argument('--limit',type=int,default=5)
    fit.add_argument('--workers',type=int,default=3)
    args = parser.parse_args()
    (prepare if args.action=='prepare' else review)(args)
