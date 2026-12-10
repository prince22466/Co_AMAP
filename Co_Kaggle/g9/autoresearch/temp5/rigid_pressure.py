"""Compress unit-square packings through progressively smaller rigid groups."""

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import ctypes
from decimal import Decimal
import json
from pathlib import Path
from time import perf_counter

import numpy as np
from scipy.optimize import minimize
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import dijkstra
from scipy.spatial import cKDTree

from autoresearch.common.geometry import groups, save_candidates
from autoresearch.common.polish import CLEARANCE, decimal_rows, pair_geometry, spans
from autoresearch.temp2.search_gpu import Pressure, recenter
from autoresearch.temp4.tighten_roundtrip import evaluate_transports
from autoresearch.temp5.contact_modes import switched_faces
from autoresearch.temp5.refit import assess, float_side, refine
from autoresearch.temp5.setup import ROOT, targets


class RigidPressure:
    def __init__(self,native,pose,labels):
        self.native = native
        self.pose = pose
        self.labels = labels
        self.groups = int(labels.max())+1
        counts = np.bincount(labels)
        self.centers = np.column_stack([np.bincount(labels,weights=axis)/counts for axis in pose[:,:2].T])
        self.local = pose[:,:2]-self.centers[labels]
        self.radii = np.full(self.groups,.71)
        np.maximum.at(self.radii,labels,np.linalg.norm(self.local,axis=1))

    def transform(self,flat):
        shapes = flat.reshape(-1,3)
        angle = (shapes[:,2]/self.radii)[self.labels]
        c,s = np.cos(angle),np.sin(angle)
        x,y = self.local.T
        local = np.column_stack((c*x-s*y,s*x+c*y))
        pose = np.column_stack((local+(self.centers+shapes[:,:2])[self.labels],self.pose[:,2]+angle))
        return pose,local

    def objective(self,flat,box,origin,pin):
        pose,local = self.transform(flat)
        value,gradient,_ = self.native.objective(pose.ravel(),len(pose),box)
        x,y,angle = gradient.reshape(-1,3).T
        derivative = -x*local[:,1]+y*local[:,0]+angle
        sum_x,sum_y,turn = [np.bincount(self.labels,weights=axis) for axis in (x,y,derivative)]
        shape = np.column_stack((sum_x,sum_y,turn/self.radii))
        delta = flat-origin
        return value+.5*pin*float(delta@delta),shape.ravel()+pin*delta

    def fit(self,box,iterations,start=None,pin=0.):
        origin = np.zeros(3*self.groups) if start is None else start.ravel()
        state = minimize(self.objective,origin,args=(box,origin,pin),method='L-BFGS-B',jac=True,
                         options={'maxiter':iterations,'gtol':1e-10,'ftol':1e-16,'maxls':32})
        pose,_ = self.transform(state.x)
        _,_,worst = self.native.objective(pose.ravel(),len(pose),box)
        return pose,int(state.nfev),float(worst)


class SeamPressure(Pressure):
    def __init__(self,path,pairs,allowance):
        super().__init__(path)
        self.seam = self.library.packing_seam_energy
        self.integer = ctypes.POINTER(ctypes.c_int)
        self.seam.argtypes = [self.pointer,ctypes.c_int,ctypes.c_double,ctypes.c_double,self.integer,
                              self.pointer,ctypes.c_int,self.pointer,self.pointer]
        self.seam.restype = ctypes.c_double
        self.pairs = np.ascontiguousarray(pairs,dtype=np.int32)
        self.allowance = np.ascontiguousarray(allowance,dtype=float)

    def objective(self,coordinates,n,length):
        gradient = np.empty_like(coordinates)
        worst = ctypes.c_double()
        result = self.seam(coordinates.ctypes.data_as(self.pointer),n,length,CLEARANCE,
                           self.pairs.ctypes.data_as(self.integer),self.allowance.ctypes.data_as(self.pointer),
                           len(self.pairs),gradient.ctypes.data_as(self.pointer),ctypes.byref(worst))
        return result,gradient,worst.value


def partition(pose,count,rng,angle_bias):
    i,j,dx,dy,_,_,projection,angle,support = pair_geometry(pose,1.56)
    gap = abs(projection).max(axis=1)-support
    weight = np.hypot(dx,dy)*(1+angle_bias*abs(np.sin(2*angle)))*(1.+2.*np.maximum(gap,0.))
    graph = coo_matrix((np.tile(weight,2),(np.r_[i,j],np.r_[j,i])),shape=(len(pose),len(pose))).tocsr()
    seed = int(rng.integers(len(pose)))
    best = dijkstra(graph,indices=seed)
    labels = np.zeros(len(pose),dtype=int)
    for label in range(1,count):
        seed = int(np.argmax(best))
        distance = dijkstra(graph,indices=seed)
        take = distance<best
        best[take] = distance[take]
        labels[take] = label
    if not np.isfinite(best).all():
        missing = np.flatnonzero(~np.isfinite(best))
        labels[missing] = np.arange(count,count+len(missing))
    return labels


def subdivide(pose,labels):
    refined = np.empty_like(labels)
    next_label = 0
    for group in range(int(labels.max())+1):
        tiles = np.flatnonzero(labels==group)
        if len(tiles)<=3:
            refined[tiles] = next_label
            next_label += 1
            continue
        xy = pose[tiles,:2]-pose[tiles,:2].mean(axis=0)
        direction = np.linalg.svd(xy,full_matrices=False)[2][0]
        left,right = np.array_split(tiles[np.argsort(xy@direction,kind='stable')],2)
        refined[left],refined[right] = next_label,next_label+1
        next_label += 2
    return refined


def driver(model,side,variant,amount,rng):
    x,y = (model.centers/side).T
    if variant=='tilt':
        phase = rng.uniform(-np.pi,np.pi)
        turn = np.sin(2.*np.pi*x+phase)*np.sin(2.*np.pi*y-phase/2)
        raw = np.c_[.45*np.cos(2.*np.pi*x+phase),.45*np.cos(2.*np.pi*y-phase/2),turn]
    else:
        raw = rng.normal(0.,1.,(model.groups,3))
        raw -= raw.mean(axis=0)
    return raw*amount/np.max(np.linalg.norm(raw,axis=1))


def reflect(pose,tiles,angle):
    result = pose.copy()
    points = pose[tiles,:2]
    center = points.mean(axis=0)
    axis = np.array([np.cos(angle),np.sin(angle)])
    delta = points-center
    result[tiles,:2] = center+2.*(delta@axis)[:,None]*axis-delta
    result[tiles,2] = (2.*angle-pose[tiles,2]+np.pi/4)%(np.pi/2)-np.pi/4
    return result


def reflected_start(pose,labels,rng):
    options = []
    for group in range(int(labels.max())+1):
        tiles = np.flatnonzero(labels==group)
        if len(tiles)<5 or np.count_nonzero(abs(pose[tiles,2])>.08)<3:
            continue
        points = pose[tiles,:2]
        close = cKDTree(points)
        _,_,axes = np.linalg.svd(points-points.mean(axis=0),full_matrices=False)
        principal = np.arctan2(axes[0,1],axes[0,0])
        for angle in (0.,np.pi/4,np.pi/2,principal):
            candidate = reflect(pose,tiles,angle)
            distance,match = close.query(candidate[tiles,:2])
            differences = (candidate[tiles,2]-pose[tiles[match],2]+np.pi/4)%(np.pi/2)-np.pi/4
            altered = int(np.count_nonzero(abs(differences)>.115))
            if altered>=3:
                score = np.sqrt(np.mean(distance**2))+.055*distance.max()-.004*min(altered,12)
                options.append((score,group,angle,altered))
    if not options:
        return pose,None,None
    options.sort()
    rank = int(rng.integers(min(5,len(options))))
    _,group,angle,_ = options[rank]
    return reflect(pose,np.flatnonzero(labels==group),angle),group,float(angle)


def controls(native,seam_library=None):
    base = np.array([[.50,.54,0.],[1.53,.56,.05],[.61,1.52,-.04],[1.51,1.52,.07]])
    labels = np.array([0,0,1,1])
    model = RigidPressure(native,base,labels)
    probe = np.array([.032,-.01,-.049,-.015,.026,.040])
    origin = np.zeros(len(probe))
    _,exact = model.objective(probe,2.,origin,.017)
    h = np.eye(len(probe))*2e-6
    finite = [(model.objective(probe+d,2.,origin,.017)[0]-model.objective(probe-d,2.,origin,.017)[0])/4e-6 for d in h]
    np.testing.assert_allclose(exact,finite,atol=1e-9,rtol=0.)
    changed,_ = model.transform(probe)
    for i in (0,2):
        np.testing.assert_allclose(np.linalg.norm(changed[i+1,:2]-changed[i,:2]),
                                   np.linalg.norm(base[i+1,:2]-base[i,:2]),atol=1e-13,rtol=0.)
        np.testing.assert_allclose(changed[i+1,2]-changed[i,2],base[i+1,2]-base[i,2],atol=1e-13,rtol=0.)
    np.testing.assert_equal(len(np.unique(partition(base,2,np.random.default_rng(16),1.))),2)
    tiles = np.array([0,2,3])
    mirrored = reflect(base,tiles,.39)
    np.testing.assert_allclose(reflect(mirrored,tiles,.39),base,atol=1e-14,rtol=0.)
    if seam_library is not None:
        pairs = np.array([[0,1],[0,2],[0,3],[1,2],[1,3],[2,3]])
        zero = SeamPressure(seam_library,pairs,np.zeros(len(pairs)))
        for actual,expected in zip(zero.objective(changed.ravel(),4,2.),native.objective(changed.ravel(),4,2.),strict=True):
            np.testing.assert_allclose(actual,expected,rtol=0.,atol=1e-15)
        soft = SeamPressure(seam_library,pairs,np.array([0.,.04,.02,.007,.023,.01]))
        model = RigidPressure(soft,base,labels)
        _,exact = model.objective(probe,2.,origin,.017)
        finite = [(model.objective(probe+d,2.,origin,.017)[0]-model.objective(probe-d,2.,origin,.017)[0])/4e-6 for d in h]
        np.testing.assert_allclose(exact,finite,atol=1e-9,rtol=0.)
        aligned = np.array([.50,.60,0.,1.38,.60,0.])
        energy,gradient,worst = SeamPressure(seam_library,[[0,1]],[.045]).objective(aligned,2,2.3)
        overlap = .12+CLEARANCE
        np.testing.assert_allclose((energy,gradient[0],gradient[3],worst),
                                   ((overlap-.045)**2,2.*(overlap-.045),-2.*(overlap-.045),overlap),
                                   atol=1e-14,rtol=0.)


def seam_candidates(pose,labels):
    i,j,*_,projection,angle,support = pair_geometry(pose,1.58)
    gap = abs(projection).max(axis=1)-support
    seam = (labels[i]!=labels[j])&(gap<.16)
    pairs = np.column_stack((i[seam],j[seam]))
    taper = (.45+.55*abs(np.sin(2.*angle[seam]))) * np.maximum(.25,1.-np.maximum(gap[seam],0.)/.21)
    return pairs,taper


def screen(job):
    n,index,source,pose,target,incumbent,blocks,angle_bias,variant,amount,profile,seed,iterations,depth,margin = job
    clock = perf_counter()
    native = Pressure(ROOT/'grow_energy.dll')
    side = float(max(spans(pose)))
    high = max(side,incumbent)+.035
    start = recenter(pose,high)
    rng = np.random.default_rng(seed)
    labels = partition(start,blocks,rng,angle_bias)
    old_seam = seam_candidates(start,labels) if depth else None
    reflected_group,reflected_angle = None,None
    if profile=='reflected':
        start,reflected_group,reflected_angle = reflected_start(start,labels,rng)
    model = RigidPressure(native,start,labels)
    offsets = driver(model,high,variant,amount,rng) if amount else np.zeros((model.groups,3))
    phases = []
    pairs = np.empty((0,2),dtype=int)
    if depth:
        pairs,taper = seam_candidates(start,labels)
        if reflected_group is not None:
            old_pairs,old_taper = old_seam
            values = dict(zip(map(tuple,old_pairs),old_taper,strict=True))
            for pair,value in zip(map(tuple,pairs),taper,strict=True):
                values[pair] = max(values.get(pair,0.),value)
            pairs,taper = np.array(list(values)),np.array(list(values.values()))
        library = ROOT/'rigid_seams.dll'
        steps = ((incumbent+.013,1.),(incumbent*.65+target*.35,.46),(incumbent*.25+target*.75,.13))
        if margin:
            steps = ((max(side,incumbent)+margin,1.),(incumbent+.42*margin,.62),
                     (incumbent+.15*margin,.34),(incumbent+.008,.12))
        for step,(box,level) in enumerate(steps):
            if step:
                labels = subdivide(start,labels)
            start = recenter(start,box)
            soft = SeamPressure(library,pairs,taper*depth*level)
            model = RigidPressure(soft,start,labels)
            start,evaluations,worst = model.fit(box,iterations,offsets if not step else None,pin=.002 if not step else 0.)
            phases.append((model.groups,box,evaluations,worst))
        for box in (incumbent+.15*margin,incumbent+.002) if margin else (incumbent+.002,):
            model = RigidPressure(native,recenter(start,box),np.arange(n))
            start,evaluations,worst = model.fit(box,2*iterations)
            phases.append((model.groups,box,evaluations,worst))
    elif profile=='split':
        start,evaluations,worst = model.fit(high,iterations,offsets,pin=.004)
        phases.append((model.groups,high,evaluations,worst))
        for box in (side+.009,incumbent+.002):
            labels = subdivide(start,labels)
            start = recenter(start,box)
            model = RigidPressure(native,start,labels)
            start,evaluations,worst = model.fit(box,iterations)
            phases.append((model.groups,box,evaluations,worst))
    else:
        start,_ = model.transform(offsets)
        for stage,box in enumerate((high,side+.009,incumbent+.002)):
            if stage:
                start = recenter(start,box)
            model = RigidPressure(native,start,np.arange(n))
            start,evaluations,worst = model.fit(box,iterations)
            phases.append((model.groups,box,evaluations,worst))
    safe_side = float_side(start)[0]
    placed = recenter(start,target)
    full = RigidPressure(native,placed,np.arange(n))
    # Keep one full-pressure evaluation trace for the final target fit in each path.
    placed,evaluations,worst = full.fit(target,2*iterations)
    phases.append((n,target,evaluations,worst))
    current,(violation,loss) = assess(native,placed,target)
    estimated,_ = float_side(current)
    row = dict(n=n,index=index,source=source,start_side=side,profile=profile,blocks=blocks,
               angle_bias=angle_bias,variant=variant,amount=amount,seed=seed,phases=phases,seam_depth=depth,
               seam_pairs=len(pairs),reflected_group=reflected_group,reflected_angle=reflected_angle,
               warm_margin=margin,
               switches=switched_faces(pose,current),violation=violation,loss=loss,
               wide_side=safe_side if np.isfinite(safe_side) else None,
               side_estimate=estimated if np.isfinite(estimated) else None,seconds=perf_counter()-clock)
    return row,start,current


def finalize(job):
    record,pose,box,incumbent,mode = job
    n,index = record['n'],record['index']
    info,safe,_ = refine(ROOT/'grow_energy.dll',(n,'rigid_pressure',index),pose,box,incumbent)
    rows = list(decimal_rows(safe)) if safe is not None else None
    checks = evaluate_transports(n,rows) if rows is not None else None
    return dict(n=n,index=index,source=record['source'],profile=record['profile'],mode=mode,
                violation=info[3],additional_lps=info[-1],checks=checks),rows


def finalist_jobs(args,screened,specs):
    for n,spec in specs.items():
        incumbent = float(spec['incumbent_side'])
        target = float(spec['published_side'])
        candidates = [case for case in screened if case[0]['n']==n]
        for mode,pose_index,box in (('target',2,target),('near',1,incumbent-.00025)):
            groups = {}
            for entry in candidates:
                row = entry[0]
                groups.setdefault(row['profile'],[]).append(entry)
            for cases in groups.values():
                if mode=='target':
                    best = sorted(cases,key=lambda entry:(entry[0]['violation'],entry[0]['loss'],entry[0]['index']))
                else:
                    best = sorted(cases,key=lambda entry:(entry[0]['wide_side'] or np.inf,entry[0]['violation'],entry[0]['index']))
                for entry in best[:args.finalists]:
                    yield entry[0],entry[pose_index],box,incumbent,mode


def run(args):
    controls(Pressure(ROOT/'grow_energy.dll'),ROOT/'rigid_seams.dll' if args.seam_depth else None)
    specs = {int(r['n']):r for r in targets() if int(r['n']) in args.sizes}
    best = {n:Decimal(r['incumbent_side']) for n,r in specs.items()}
    pool = {n:[] for n in specs}
    for path in [ROOT/'incumbent.csv',*args.seeds]:
        for n,rows in groups(path):
            if n in pool:
                pool[n].append((path.as_posix(),np.asarray(rows,dtype=float)))
    plans = []
    for n,spec in specs.items():
        for source,pose in pool[n]:
            for count in args.blocks:
                for amount in args.amplitudes:
                    for recipe in range(args.recipes):
                        name,angle_bias = ('tilt',3.3) if recipe%2 else ('random',6.5)
                        seed = args.seed+10007*n+197*len(plans)
                        seam_type = 'reflected' if args.reflect else 'seams'
                        profiles = [(seam_type,depth) for depth in args.seam_depth] if args.seam_depth else [('split',0.)]
                        if args.controls:
                            profiles.append(('independent',0.))
                        for profile,depth in profiles:
                            plans.append((n,len(plans),source,pose,float(spec['published_side']),float(best[n]),
                                          count,angle_bias,name,amount,profile,seed,args.iterations,depth,args.margin))
    args.output.mkdir(parents=True,exist_ok=False)
    screened,checked = [],[]
    wins = {}
    with ProcessPoolExecutor(max_workers=args.workers) as executor, \
            (args.output/'trials.jsonl').open('x',encoding='utf-8') as journal:
        pending = [executor.submit(screen,job) for job in plans]
        for done,future in enumerate(as_completed(pending),1):
            row,wide,tight = future.result()
            screened.append((row,wide,tight))
            journal.write(json.dumps(row)+'\n')
            journal.flush()
            if done%12==0 or done==len(plans):
                print(f'Screened {done}/{len(plans)} full-layout paths',flush=True)
        refs = [executor.submit(finalize,job) for job in finalist_jobs(args,screened,specs)]
        for future in as_completed(refs):
            record,rows = future.result()
            checked.append(record)
            n,index,kind = record['n'],record['index'],record['mode']
            values = [item['side'] for item in record['checks'].values()] if record['checks'] else []
            if values and all(values):
                side = max(map(Decimal,values))
                save_candidates(args.output/f'closest_{n}_{index}_{kind}.csv',{n:rows})
                if side<best[n]:
                    best[n] = side
                    wins[n] = rows
                    save_candidates(args.output/'verified_improvements.csv',wins)
                    print(f'n={n}: v20 accepted {side}',flush=True)
    result = dict(paths=len(plans),refits=checked,best={n:str(v) for n,v in best.items()})
    (args.output/'result.json').write_text(json.dumps(result,indent=2)+'\n',encoding='utf-8')


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output',type=Path)
    parser.add_argument('--sizes',nargs='+',choices=(456,738,794),default=[456,738,794],type=int)
    parser.add_argument('--seeds',type=Path,nargs='*',default=[])
    parser.add_argument('--blocks',nargs='+',type=int,default=[14,27])
    parser.add_argument('--amplitudes',nargs='+',type=float,default=[.06,.15])
    parser.add_argument('--recipes',type=int,default=2)
    parser.add_argument('--iterations',type=int,default=120)
    parser.add_argument('--finalists',type=int,default=3)
    parser.add_argument('--workers',type=int,default=4)
    parser.add_argument('--seed',type=int,default=573144)
    parser.add_argument('--controls',action='store_true')
    parser.add_argument('--seam-depth',type=float,nargs='+',default=[])
    parser.add_argument('--reflect',action='store_true')
    parser.add_argument('--margin',type=float,default=0.)
    args = parser.parse_args()
    if (min(args.recipes,args.iterations,args.finalists,args.workers,*args.blocks)<=0 or min(args.amplitudes)<0. or
            max(args.blocks)>min(args.sizes) or args.margin<0. or (args.seam_depth and min(args.seam_depth)<=0.)):
        parser.error('Use positive search budgets and valid group counts and amplitudes')
    if args.reflect and not args.seam_depth:
        parser.error('--reflect requires --seam-depth')
    if args.margin and not args.seam_depth:
        parser.error('--margin requires --seam-depth')
    run(args)
