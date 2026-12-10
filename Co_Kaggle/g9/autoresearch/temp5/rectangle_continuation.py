"""Use temporary rectangular containers to reach tight square packings."""

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import csv
import ctypes
from decimal import Decimal
import json
from pathlib import Path
from time import perf_counter

import numpy as np
from scipy.optimize import minimize

from autoresearch.common.geometry import groups, save_candidates
from autoresearch.common.polish import CLEARANCE, decimal_rows, half_extent, linear_step, normalize, pair_geometry, spans
from autoresearch.temp2.insertion_relax import insertions
from autoresearch.temp2.search_gpu import Pressure
from autoresearch.temp3.prepare_requested import signature
from autoresearch.temp4.tighten_roundtrip import evaluate_transports
from autoresearch.temp5.refit import float_side, refine
from autoresearch.temp5.seam_refill import load
from autoresearch.temp5.setup import ROOT, targets


SAFE_PAD = 3e-7


class RectanglePressure(Pressure):
    def __init__(self, path):
        super().__init__(path)
        self.rectangular = self.library.packing_rectangle_energy
        self.rectangular.argtypes = [self.pointer, ctypes.c_int, ctypes.c_double, ctypes.c_double,
                                     ctypes.c_double, self.pointer, self.pointer]
        self.rectangular.restype = ctypes.c_double

    def evaluate(self, coordinates, sides):
        gradient = np.empty_like(coordinates)
        worst = ctypes.c_double()
        width, height = sides
        score = self.rectangular(coordinates.ctypes.data_as(self.pointer), len(coordinates)//3,
                                 width, height, CLEARANCE, gradient.ctypes.data_as(self.pointer),
                                 ctypes.byref(worst))
        return score, gradient, worst.value

    def relax(self, pose, box, iterations):
        start = np.ascontiguousarray(pose,dtype=np.float64).ravel()
        def loss(points):
            return self.evaluate(points,box)[:2]
        result = minimize(loss,start,jac=True,method='L-BFGS-B',
                          options={'maxiter':iterations,'gtol':1e-10,'ftol':1e-16,'maxls':25})
        return result.x.reshape(-1,3)


def centered(pose, box):
    pose = normalize(pose)
    pose[:,:2] += (box-spans(pose))/2
    return pose


def reshape(pose, old, new, weight):
    pose = pose.copy()
    pose[:,:2] = (pose[:,:2]-old/2)*(1+weight*(new/old-1))+new/2
    return pose


def stage_boxes(target, opening, axis, crossed):
    side = target+.055
    slope = np.log1p(opening/side)*axis
    margins = [.055,.051,.041,.030,.018,.009,.003,0.]
    phases = [1.,.80,.62,.44,.28,.13,.045,0.]
    if crossed:
        phases = [1.,.65,.20,-.27,-.55,-.34,-.13,0.]
    return np.array([(target+margin)*np.exp(slope*phase*np.array([1.,-1.]))
                     for phase,margin in zip(phases,margins,strict=True)])


def boxes_from_seed(target, initial, crossed):
    mean = float(np.sqrt(np.prod(initial)))
    slope = .5*np.log(initial[0]/initial[1])
    fade = np.array([1.,.85,.68,.5,.34,.19,.075,0.])
    turn = fade if not crossed else np.array([1.,.73,.27,-.18,-.34,-.24,-.09,0.])
    side = target+(mean-target)*fade+.014*np.sin(np.pi*fade)
    return side[:,None]*np.exp(slope*turn[:,None]*np.array([1.,-1.]))


def finish_step(pressure, pose, rect, iterations, target, rng, apply_lp):
    result = pressure.relax(pose,rect,iterations)
    loss,_,worst = pressure.evaluate(result.ravel(),rect)
    if apply_lp and 1e-7<worst<.055:
        correction = linear_step(result,.016,rng,dimensions=rect-target,
                                 fixed_side=target,position_trust=.065,
                                 release_upright=True,method='highs-ipm',time_limit=.75)
        if correction is not None:
            for step in (1.,.5):
                proposal = result+step*correction
                trial_loss,_,trial_worst = pressure.evaluate(proposal.ravel(),rect)
                if (trial_worst,trial_loss)<(worst,loss):
                    result,worst,loss = proposal,trial_worst,trial_loss
                    break
    return result,worst,loss


def grid(n, box, phase):
    columns = int(np.floor(box[0]))
    rows = int(np.floor(box[1]))
    if min(columns,rows)<1 or rows*columns<n:
        return None
    missing = rows*columns-n
    if missing>2*rows:
        return None
    counts = np.full(rows,columns,dtype=int)-missing//rows
    order = np.argsort((np.arange(rows)*max(1,rows//2+1)+phase) % rows,kind='stable')
    counts[order[:missing%rows]] -= 1
    result = []
    for row,count in enumerate(counts):
        if phase==0:
            offset = 0.
        elif phase==1:
            offset = (row+count)%2*(box[0]-count)
        else:
            offset = (box[0]-count) * (.2+.6*row/max(1,rows-1))
        y = .5+row+(box[1]-rows)*(.15+.65*row/max(1,rows-1))
        result.extend((.5+column+offset,y,0.) for column in range(count))
    return np.array(result)


def repair_path(job):
    n,label,index,pose,opening,axis,crossed,styles,published,iterations,library,initial_box = job
    clock = perf_counter()
    pressure = RectanglePressure(library)
    target = float(published)-SAFE_PAD
    boxes = stage_boxes(target,opening,axis,crossed) if initial_box is None else boxes_from_seed(
        target,initial_box,crossed
    )
    initial = boxes[0]
    rng = np.random.default_rng(41509*n+index*51)
    if label=='grid':
        starts = [(0.,grid(n,initial,styles))]
        if starts[0][1] is None:
            return [],index
    else:
        origin = centered(pose,spans(pose))
        prepared = reshape(origin,spans(origin),initial,.64 if initial_box is None else 0.)
        if len(pose)==n-1:
            prepared = pressure.relax(prepared,initial,max(100,iterations))
            starts = list(insertions(prepared,initial,styles,spacing=.75))
        else:
            starts = [(0.,prepared)]
    output = []
    for slot,(insertion_loss,current) in enumerate(starts):
        if label=='grid':
            jitter = rng.uniform(-.015,.015,size=(n,3))
            if styles:
                # Break row alignment along an oblique line as the box turns square.
                x,y = (current[:,:2]/initial-.5).T
                jitter[:,2] += .035*np.tanh(5*(x+(-1)**styles*y))
            current += jitter
        baseline = float(max(spans(current)))
        best_side,best = float('inf'),None
        residuals = []
        prior = initial
        for stage,rect in enumerate(boxes):
            if stage:
                current = reshape(current,prior,rect,.56 if crossed else .76)
            current,worst,loss = finish_step(
                pressure,current,rect,iterations if stage+1<len(boxes) else iterations*3,
                target,rng,stage in (4,7)
            )
            residuals.append(worst)
            side,safe = float_side(current)
            if side<best_side:
                best_side,best=side,safe
            prior=rect
        result = (n,label,index,slot,opening,axis,int(crossed),baseline,insertion_loss,
                  residuals[-1],float(loss),best_side,residuals,perf_counter()-clock)
        output.append((result,current,best))
    return output,index


def controls(library):
    rectangle = RectanglePressure(library)
    ordinary = ROOT.parent/'temp1/pressure.dll'
    square = Pressure(ordinary)
    rng = np.random.default_rng(123879)
    pose = np.column_stack((rng.uniform(-.08,4.7,(26,2)),rng.uniform(-.7,.7,26)))
    raw = pose.ravel()
    base = square.objective(raw,len(pose),4.6)
    actual = rectangle.evaluate(raw,np.array([4.6,4.6]))
    assert base[0]==actual[0] and base[2]==actual[2]
    np.testing.assert_array_equal(base[1],actual[1])

    box = np.array([4.3,5.1])
    energy,grad,worst = rectangle.evaluate(raw,box)
    _,_,dx,dy,_,_,dot,_,support = pair_geometry(pose,1.5)
    neighbors = np.maximum(abs(dx),abs(dy))<1.5
    pair_gaps = np.maximum(0,support-np.max(abs(dot),axis=1)+CLEARANCE)[neighbors]
    half=half_extent(pose[:,2,None])
    walls = np.maximum(0,np.r_[half-pose[:,:2],pose[:,:2]+half-box]).ravel()
    values = np.r_[walls,pair_gaps]
    np.testing.assert_allclose([energy,worst],[values@values,max(values)],rtol=0.,atol=2e-13)
    for _ in range(10):
        direction=rng.normal(size=len(raw))
        direction /= np.linalg.norm(direction)
        plus,minus=(rectangle.evaluate(raw+step*1e-6*direction,box)[0] for step in (1.,-1.))
        np.testing.assert_allclose((plus-minus)/2e-6,direction@grad,rtol=0.,atol=2e-8)
    design=grid(19,np.array([5.11,4.02]),1)
    assert len(design)==19 and rectangle.evaluate(design.ravel(),np.array([5.11,4.02]))[2]<3e-8
    endpoints=boxes_from_seed(4.5,np.array([4.75,4.30]),True)
    np.testing.assert_allclose(endpoints[[0,-1]],[[4.75,4.30],[4.5,4.5]],atol=2e-15,rtol=0.)


def prepare_box_jobs(args, specs, library):
    designs = {n:[] for n in specs}
    for source in args.seed_crops:
        if (source/'summary.csv').is_file():
            with (source/'summary.csv').open(encoding='utf-8',newline='') as stream:
                listing = [(row,source/f'seats_{row["profile"]}.txt') for row in csv.DictReader(stream)]
        else:
            listing = []
            for path in sorted(source.glob('summary_*.csv')):
                with path.open(encoding='utf-8',newline='') as stream:
                    suffix = path.stem.removeprefix('summary_')
                    row = next(csv.DictReader(stream))
                    listing.append((row,source/f'seeds_{suffix}.txt'))
        for row,path in listing:
            n = int(row['n'])
            if n not in specs or not path.is_file() or int(row['count'])<n-1:
                continue
            _,_,pose = next(load(path))
            if len(pose) not in (n-1,n):
                continue
            raw = spans(pose)+1e-6
            box = raw if len(pose)==n else np.maximum(raw,[float(row['width']),float(row['height'])])
            designs[n].append((source.name,path.stem,box,pose))
    jobs = []
    for n,candidates in designs.items():
        target = float(specs[n]['published_side'])
        unique = set()
        def rank(candidate):
            _,_,box,pose = candidate
            return (n-len(pose),float(np.abs(box-target).sum()))
        for donor,label,box,pose in sorted(candidates,key=rank):
            key = signature(pose),tuple(np.round(box,4))
            if key in unique:
                continue
            unique.add(key)
            for crossed in args.paths:
                jobs.append((n,f'{donor}/{label}',len(jobs),pose,float(abs(box[0]-box[1])),
                             1 if box[0]>=box[1] else -1,crossed,args.sites,target,
                             args.iterations,library,box))
            if len(unique)==args.crop_limit:
                break
    return jobs


def prepare_jobs(args, specs, library):
    incumbent = dict(groups(ROOT/'incumbent.csv'))
    previous = dict(groups(ROOT/'predecessors.csv'))
    jobs = []
    for n,row in specs.items():
        target = float(row['published_side'])-SAFE_PAD
        arrays = [('incumbent',np.asarray(incumbent[n],dtype=float)),
                  ('predecessor',np.asarray(previous[n-1],dtype=float))]
        donor = ROOT/'refreshed_fault'/f'seeds_{n}.txt'
        if donor.is_file():
            _,_,partial=next(load(donor))
            if len(partial)==n-1 and signature(partial)!=signature(arrays[-1][1]):
                arrays.append(('refreshed_fault',partial))
        for label,pose in arrays:
            for opening in args.openings:
                for axis in (-1,1):
                    for crossed in args.paths:
                        trials = args.sites if len(pose)==n-1 else 0
                        jobs.append((n,label,len(jobs),pose,opening,axis,crossed,trials,target+SAFE_PAD,
                                     args.iterations,library,None))
        for opening in args.openings:
            for axis in (-1,1):
                for phase in (0,1,2):
                    box = stage_boxes(target,opening,axis,False)[0]
                    if grid(n,box,phase) is not None:
                        jobs.append((n,'grid',len(jobs),None,opening,axis,bool(phase%2),phase,
                                     target+SAFE_PAD,args.iterations,library,None))
    return jobs


def run(args):
    library = args.library.resolve()
    controls(library)
    specs = {int(row['n']):row for row in targets() if int(row['n']) in args.sizes}
    if set(args.sizes)!=specs.keys():
        raise ValueError('Select only pinned Temp 5 targets')
    jobs = prepare_box_jobs(args,specs,library) if args.seed_crops else prepare_jobs(args,specs,library)
    args.output.mkdir(parents=True,exist_ok=False)
    best = {n:Decimal(row['incumbent_side']) for n,row in specs.items()}
    screened = {n:[] for n in specs}
    winners = {}
    checks = []

    def verify(n,index,slot,pose,kind):
        rows = list(decimal_rows(pose))
        verification=evaluate_transports(n,rows)
        checked = [verification[k]['side'] for k in ('decimal','float64_round_trip')]
        computed = max(map(Decimal,checked)) if all(checked) else None
        checks.append(dict(n=n,path=index,slot=slot,stage=kind,checks=verification))
        if computed is not None:
            save_candidates(args.output/f'closest_{n}_{index}_{slot}_{kind}.csv',{n:rows})
            if computed<best[n]:
                best[n]=computed
                winners[n]=rows
                save_candidates(args.output/'verified_improvements.csv',winners)
                print(f'n={n}: v20 accepted {computed}, target {specs[n]["published_side"]}',flush=True)

    with ProcessPoolExecutor(max_workers=args.workers) as pool, \
            (args.output/'trials.csv').open('x',encoding='utf-8',newline='') as stream:
        writer=csv.writer(stream,lineterminator='\n')
        writer.writerow(('n','source','index','site','opening','axis','crossed','initial_side','insertion_loss',
                         'target_violation','target_loss','best_dilated_side','stage_violations','seconds'))
        pending = [pool.submit(repair_path,job) for job in jobs]
        for i, future in enumerate(as_completed(pending),1):
            results,_ = future.result()
            for row,pose,safe in results:
                n,_,path,slot=row[:4]
                writer.writerow(row)
                screened[n].append((row,pose,safe))
            stream.flush()
            if i%12==0 or i==len(jobs):
                print(f'Finished {i}/{len(jobs)} rectangle starts',flush=True)
        finalists = []
        for n,batch in screened.items():
            by_loss = sorted(batch,key=lambda entry:(entry[0][9],entry[0][10]))
            by_side = sorted(batch,key=lambda entry:entry[0][11])
            direct = [item for item in by_side if item[2] is not None][:2]
            for row,_,safe in direct:
                verify(n,row[2],row[3],safe,'path')
            retained = {}
            for row,pose,_ in by_loss[:args.finalists]+by_side[:args.finalists]:
                retained.setdefault(row[2:4],pose)
            for (path,site), pose in retained.items():
                record = n,f'rectangle_{path}',site
                finalists.append((path,site,pool.submit(refine,library,record,pose,
                                                       float(specs[n]['published_side']),float(best[n]))))
        handles = {future:(path,site) for path,site,future in finalists}
        for future in as_completed(handles):
            row,finished,_ = future.result()
            if finished is not None:
                verify(row[0],*handles[future],finished,'refit')
    result = {'starts':len(jobs),'paths':sum(map(len,screened.values())),'refits':len(finalists),
              'verified':checks,'best_side':{n:str(side) for n,side in best.items()}}
    (args.output/'result.json').write_text(json.dumps(result,indent=2)+'\n',encoding='utf-8')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output',type=Path)
    parser.add_argument('--library',type=Path,default=ROOT/'rectangle_pressure.dll')
    parser.add_argument('--sizes',nargs='+',type=int,default=[456,738,794])
    parser.add_argument('--workers',type=int,default=3)
    parser.add_argument('--openings',nargs='+',type=float,default=[.26,.62,.90])
    parser.add_argument('--paths',type=int,nargs='+',choices=(0,1),default=[0,1])
    parser.add_argument('--sites',type=int,default=2)
    parser.add_argument('--iterations',type=int,default=170)
    parser.add_argument('--finalists',type=int,default=2)
    parser.add_argument('--seed-crops',nargs='+',type=Path)
    parser.add_argument('--crop-limit',type=int,default=5)
    args=parser.parse_args()
    if min(args.workers,args.sites,args.iterations,args.finalists,args.crop_limit,*args.openings)<=0:
        parser.error('Positive search budgets are required')
    run(args)
