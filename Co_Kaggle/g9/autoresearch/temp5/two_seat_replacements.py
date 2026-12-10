"""Find two variable-size squares that can replace one tile of a one-short packing."""

import argparse
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor, as_completed
import json
from pathlib import Path
from time import perf_counter

import numpy as np
from scipy.spatial import cKDTree

from autoresearch.common.contact_lp import Contacts
from autoresearch.common.geometry import groups
from autoresearch.common.polish import add_clearance, half_extent, normalize, pair_geometry, spans
from autoresearch.temp2.search_gpu import recenter
from autoresearch.temp5.graft_augment_seeds import ALTERNATES
from autoresearch.temp5.insertion_disjunction import InsertionMIP
from autoresearch.temp5.setup import ROOT, targets


PAIR_GAP = 3e-9
CHECKPOINTS = ('long_rows_checkpoint_fixed', 'long_rows_n738_clearance')


def largest_sizes(points, angle, neighbors, box):
    dx,dy = np.moveaxis(points[:,None,:]-neighbors[:,:,:2],-1,0)
    orient = neighbors[:,:,2]
    c,s = np.cos(orient),np.sin(orient)
    from_neighbor = np.maximum(abs(c*dx+s*dy),abs(c*dy-s*dx))
    c,s = np.cos(angle),np.sin(angle)
    own = np.maximum(abs(c*dx+s*dy),abs(c*dy-s*dx))
    reach = half_extent(orient-angle)
    allowed = np.maximum(2.*(own-reach-PAIR_GAP),(from_neighbor-.5-PAIR_GAP)/reach)
    wall = np.minimum(points,box-points).min(axis=1)/half_extent(angle)
    return allowed,np.clip(wall,0.,1.)


def shortlist(seats, limit, bins, center=None):
    ordered = np.argsort(-seats[:,3],kind='stable')
    keys = np.rint(seats[ordered,:3]/bins).astype(np.int32)
    _,ids = np.unique(keys,axis=0,return_index=True)
    chosen = seats[ordered[np.sort(ids)]]
    if center is None or len(chosen)<=limit:
        return chosen[:limit]
    delta = (chosen[:,:2]-center)
    sectors = np.floor(2.5*np.arctan2(delta[:,1],delta[:,0])).astype(int)
    rings = np.floor(np.linalg.norm(delta,axis=1)/.23).astype(int)
    _,ids = np.unique(np.c_[sectors,rings],axis=0,return_index=True)
    order = np.unique(np.r_[np.arange(limit//3),ids])
    return chosen[order[:limit]]


def probe(host, box, step, count, limit, landmark, coupled):
    # Sixteen neighbors suffice. Unit-square centers are at least one unit apart,
    # and disjoint half-unit disks around the neighbors within sqrt(2) fit in a disk of radius sqrt(2)+.5.
    stations = np.arange(.20,box-.19,step)
    x,y = np.meshgrid(stations,stations)
    points = np.column_stack((x.ravel(),y.ravel()))
    if landmark is not None:
        points = np.vstack((points,landmark[:2]))
    ids = cKDTree(host[:,:2]).query(points,k=min(16,len(host)))[1]
    neighbors = host[ids]
    angles = np.linspace(-np.pi/4,np.pi/4,count,endpoint=False)
    angles = np.unique(np.r_[angles,0.,landmark[2] if landmark is not None else 0.])
    released = defaultdict(list)
    ordinary = []
    positions = np.arange(len(points))
    for angle in angles:
        each,wall = largest_sizes(points,angle,neighbors,box)
        first = np.argmin(each,axis=1)
        weakest = each[positions,first].copy()
        each[positions,first] = np.inf
        after = np.minimum(each.min(axis=1),wall)
        base = np.minimum(weakest,wall)
        eligible = np.flatnonzero(base>=.38)
        ordinary.append(np.c_[points[eligible],np.full(len(eligible),angle),base[eligible]])
        eligible = np.flatnonzero((after>=.42)&(after>base+.012))
        critical = ids[positions,first]
        order = np.lexsort((-after[eligible],critical[eligible]))
        selected = eligible[order]
        blocks,starts,counts = np.unique(critical[selected],return_index=True,return_counts=True)
        for tile,location,length in zip(blocks,starts,counts,strict=True):
            part = selected[location:location+length]
            take = np.c_[points[part],np.full(len(part),angle),after[part]]
            center = host[tile,:2] if coupled else None
            released[int(tile)].append(shortlist(take,max(8,limit//3),[.11,.11,.21],center))
    ordinary = shortlist(np.vstack(ordinary),limit,[.21,.21,.23])
    for tile in range(len(host)):
        # Retaining the deleted tile as a new seat gives a control against the one-insertion search.
        released[tile].append(np.r_[host[tile],1.][None,:])
    for tile in released:
        center = host[tile,:2] if coupled else None
        released[tile] = shortlist(np.vstack(released[tile]),limit,[.10,.10,.19],center)
    return ordinary,released,len(points)*len(angles)


def fit_pair_sizes(first, second, floor, ceiling):
    deltas = second[:,:2]-first[:,:2]
    dx,dy = deltas.T
    c,s = np.cos(first[:,2]),np.sin(first[:,2])
    own = np.maximum(abs(c*dx+s*dy),abs(c*dy-s*dx))
    c,s = np.cos(second[:,2]),np.sin(second[:,2])
    other = np.maximum(abs(c*dx+s*dy),abs(c*dy-s*dx))
    reach = half_extent(second[:,2]-first[:,2])
    cap_first = np.minimum(first[:,3],ceiling)
    cap_second = np.minimum(second[:,3],ceiling)
    best = np.full(len(first),-np.inf)
    widths = np.zeros((len(first),2))
    for bound,a,b in ((own,.5,reach),(other,reach,.5)):
        bound = bound-PAIR_GAP
        u = np.minimum(cap_first,(bound-b*floor)/a)
        v = np.minimum(cap_second,(bound-a*floor)/b)
        for left,right in ((u,np.minimum(cap_second,(bound-a*u)/b)),
                           (np.minimum(cap_first,(bound-b*v)/a),v)):
            area = np.where((left>=floor-1e-12)&(right>=floor-1e-12),left**2+right**2,-np.inf)
            better = area>best
            widths[better] = np.c_[left[better],right[better]]
            best[better] = area[better]
    return best,widths


def residual(pose, widths, box):
    i,j,_,_,_,_,dot,diff,_ = pair_geometry(pose,np.sqrt(2)+1e-8)
    sizes = np.ones(len(pose))
    sizes[-2:] = widths
    extent = half_extent(pose[:,2,None])*sizes[:,None]
    h = half_extent(diff)
    required = np.c_[.5*sizes[i]+h*sizes[j],h*sizes[i]+.5*sizes[j]].repeat(2,axis=1)
    gap = np.max(abs(dot)-required,axis=1)
    return float(max(0.,np.max(-gap,initial=0.),np.max(extent-pose[:,:2]),np.max(extent+pose[:,:2]-box)))


def scan(job):
    n,label,box,host,landmark,step,angles,limit,keep,coupled = job
    clock = perf_counter()
    common,released,probes = probe(host,box,step,angles,limit,landmark,coupled)
    sections = defaultdict(list)
    pairs = 0
    for tile,alone in released.items():
        if coupled:
            sites = alone[np.linalg.norm(alone[:,:2]-host[tile,:2],axis=1)>.145]
        else:
            sites = np.vstack((alone,common))
        i,j = np.triu_indices(len(sites),k=1)
        useful = i<len(alone)
        i,j = i[useful],j[useful]
        pairs += len(i)
        if not len(i):
            continue
        profiles = (('coupled',.97),) if coupled else (('free',1.),('split',.96))
        for tag,ceiling in profiles:
            value,sizes = fit_pair_sizes(sites[i],sites[j],.41,ceiling)
            selected = int(value.argmax())
            if not np.isfinite(value[selected]):
                continue
            points = sites[[i[selected],j[selected]],:3]
            widths = sizes[selected]
            candidate = np.vstack((np.delete(host,tile,axis=0),points))
            error = residual(candidate,widths,box)
            if error>1e-8:
                raise RuntimeError(f'Raw two-seat candidate has a violation of {error}')
            sections[tag].append((float(2.-value[selected]),tile,candidate,widths))
    result = []
    for tag in sections:
        selected = sorted(sections[tag],key=lambda item:item[:2])
        origins = []
        for area,tile,candidate,widths in selected:
            if any(np.linalg.norm(host[tile,:2]-p)<.82 for p in origins):
                continue
            origins.append(host[tile,:2])
            result.append((tag,area,tile,candidate,widths))
            if len(origins)==keep:
                break
    return n,label,box,result,dict(n=n,source=label,probes=probes,pairs=pairs,deleted=len(released),
                                  starts=len(result),seconds=perf_counter()-clock)


def move(job):
    n,index,label,box,tag,tile,pose,widths,seconds,reach,shift = job
    initial = float(2.-widths@widths)
    close = cKDTree(pose[-2:,:2]).query(pose[:,:2])[0]
    trust = np.where(close<reach,shift,0.)
    trust[-2:] = max(shift,.34)
    angles = {i:pose[i,2]+np.array([0.,-.065,.065]) for i in (n-2,n-1)} if tag=='coupled' else None
    model = InsertionMIP(pose,box,trust,angle_choices=angles,helpers=[n-2],free_insert=True,helper_floor=.405,
                         size_floor=.405,gap=PAIR_GAP)
    if tag=='coupled':
        for column in (model.size_index,model.scale_index[n-2]):
            model.upper[column] = .97
    result,fitted = model.solve(seconds,initial_size=max(.405,widths[1]-3e-8),
                                initial_helpers=max(.405,widths[0]-3e-8))
    row = dict(n=n,index=index,source=label,mode=tag,deleted_tile=tile,initial_deficit=initial,
               area_deficit=initial,helper_sizes=[(n-2,float(widths[0]))],size=float(widths[1]),
               status=None,nodes=0,warm=False,movable=int(np.count_nonzero(trust)),improved=False)
    if result is not None:
        row.update(status=int(result.status),nodes=max(0,int(getattr(result,'mip_node_count',0) or 0)),
                   warm=bool(getattr(result,'warm_start',False)))
    if fitted is not None:
        new = np.array([result.x[model.scale_index[n-2]],result.x[model.size_index]])
        error = residual(fitted,new,box)
        area = float(2.-new@new)
        if error<=2e-8 and area<initial:
            row.update(area_deficit=area,helper_sizes=[(n-2,float(new[0]))],
                       size=float(new[1]),residual=error,improved=True)
            pose = fitted
    return row,pose


def controls():
    a = np.array([[.50,.50,0.,1.]])
    b = np.array([[1.40,.50,0.,1.]])
    area,widths = fit_pair_sizes(a,b,.41,1.)
    np.testing.assert_allclose(area,1.64,atol=2e-8)
    assert residual(np.vstack((a[:,:3],b[:,:3])),widths[0],3.)<1e-10
    probes = np.array([[1.75,1.]])
    neighbors = np.array([[[1.,1.,0.],[3.,1.,0.]]])
    bounds,wall = largest_sizes(probes,0.,neighbors,4.)
    np.testing.assert_allclose(np.minimum(bounds,wall[:,None]),[[.5,1.]],atol=8e-9)


def saved_starts(sizes):
    candidates = {}
    for label in CHECKPOINTS:
        directory = ROOT/label
        details = {r['index']:r for r in map(json.loads,(directory/'trials.jsonl').read_text().splitlines())}
        with np.load(directory/'partial_witnesses.npz') as data:
            for key in data.files:
                _,amount,index = key.split('_')
                n = int(amount)
                size = details[int(index)]['size']
                if n in sizes and size is not None and (n not in candidates or size>candidates[n][0]):
                    candidates[n] = (size,label,data[key])
    return candidates


def open_donor(pose, box, archived):
    safe = add_clearance(pose)
    if safe is not None and max(spans(safe))<box:
        return recenter(safe,box)
    if archived:
        model = Contacts(pose,2e-5)
        solved = model.lp(3.)
        if solved.success:
            moved = normalize(pose)
            moved[:,:2] += solved.x[:-1].reshape((2,len(pose))).T
            if max(spans(moved))<box:
                return recenter(moved,box)
    return None


def runs(args):
    controls()
    specs = {int(row['n']):row for row in targets()}
    predecessor = dict(groups(ROOT/'predecessors.csv'))
    archived = saved_starts(args.sizes)
    jobs = []
    for n in args.sizes:
        target = float(specs[n]['published_side'])
        box = target-(2e-8 if args.coupled else 6e-7)
        sources = [('predecessor',np.asarray(predecessor[n-1],dtype=float),None)]
        alternate = np.asarray(dict(groups(ALTERNATES[n]))[n-1],dtype=float)
        sources.append(('alternate',alternate,None))
        if n in archived:
            _,label,pose = archived[n]
            sources.append((label,pose[:-1],pose[-1]))
        for label,pose,site in sources:
            centered = open_donor(pose,box,site is not None)
            if centered is None:
                continue
            if site is not None:
                site = site + np.r_[np.mean(centered[:,:2]-pose[:,:2],axis=0),0.]
            jobs.append((n,label,box,centered,site,args.step,args.angles,args.options,args.seeds,args.coupled))
    args.output.mkdir(parents=True,exist_ok=False)
    prepared = []
    summaries = []
    verified = {}
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        pending = [pool.submit(scan,job) for job in jobs]
        for future in as_completed(pending):
            n,label,box,result,summary = future.result()
            summaries.append(summary)
            print(f'n={n} {label}: {summary["probes"]} poses, {summary["pairs"]} pair sites',flush=True)
            prepared.extend((n,label,box,tag,tile,pose,sizes) for tag,_,tile,pose,sizes in result)
        prepared.sort(key=lambda item:(item[0],item[1],item[3],item[4]))
        with (args.output/'trials.jsonl').open('x',encoding='utf-8') as out:
            pending = [pool.submit(move,(n,index,label,box,tag,tile,pose,sizes,args.seconds,args.radius,args.move))
                       for index,(n,label,box,tag,tile,pose,sizes) in enumerate(prepared)]
            for i,future in enumerate(as_completed(pending),1):
                row,pose = future.result()
                out.write(json.dumps(row)+'\n')
                out.flush()
                verified[f"n_{row['n']}_{row['index']}"] = pose
                if i%6==0 or i==len(pending):
                    print(f'{i}/{len(pending)} checked two-seat starts and refinements',flush=True)
    np.savez_compressed(args.output/'partial_witnesses.npz',**verified)
    (args.output/'scans.json').write_text(json.dumps(summaries,indent=2)+'\n',encoding='utf-8')


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output',type=Path,nargs='?')
    parser.add_argument('--check',action='store_true')
    parser.add_argument('--sizes',nargs='+',type=int,choices=(456,738,794),default=(456,738,794))
    parser.add_argument('--step',type=float,default=.14)
    parser.add_argument('--angles',type=int,default=12)
    parser.add_argument('--options',type=int,default=34)
    parser.add_argument('--seeds',type=int,default=2)
    parser.add_argument('--workers',type=int,default=4)
    parser.add_argument('--seconds',type=float,default=6.)
    parser.add_argument('--radius',type=float,default=2.8)
    parser.add_argument('--move',type=float,default=.16)
    parser.add_argument('--coupled',action='store_true')
    args = parser.parse_args()
    if args.check:
        controls()
        print('Two-seat area and obstacle-capacity controls passed.')
    else:
        if args.output is None:
            parser.error('an output directory is required')
        runs(args)
