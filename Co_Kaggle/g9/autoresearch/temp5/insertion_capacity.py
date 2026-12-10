"""Maximise the side of an inserted square while holding the container fixed."""

import argparse
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor, as_completed
import csv
import ctypes
from decimal import Decimal
from itertools import product
import json
from pathlib import Path
from time import perf_counter
import warnings

import numpy as np
from scipy.optimize import OptimizeWarning, linprog, minimize
from scipy.sparse import coo_matrix
from scipy.spatial import cKDTree

from autoresearch.common.contact_lp import Contacts
from autoresearch.common.geometry import groups, save_candidates
from autoresearch.common.polish import decimal_rows, half_extent, spans
from autoresearch.temp2.search_gpu import Pressure, recenter
from autoresearch.temp3.prepare_requested import signature
from autoresearch.temp4.tighten_roundtrip import evaluate_transports
from autoresearch.temp5.contact_duals import open_clearances
from autoresearch.temp5.grow_insertions import cavities
from autoresearch.temp5.refit import refine
from autoresearch.temp5.seam_refill import load
from autoresearch.temp5.setup import ROOT, targets


CONTACT_GAP = 3e-9
MAX_SCALE = 1.035


def pair_data(pose,pairs,size):
    n = len(pose)
    i,j = pairs.T
    c,s = np.cos(pose[:,2]),np.sin(pose[:,2])
    dx,dy = (pose[j,:2]-pose[i,:2]).T
    x = np.column_stack((c[i],-s[i],c[j],-s[j]))
    y = np.column_stack((s[i],c[i],s[j],c[j]))
    dot = x*dx[:,None]+y*dy[:,None]
    ext = half_extent(pose[j,2]-pose[i,2])
    a,b = np.where(i==n-1,size,1.),np.where(j==n-1,size,1.)
    support = np.column_stack((a/2+b*ext,b/2+a*ext)).repeat(2,axis=1)
    return x,y,dot,support


def exact_residual(pose,pairs,box,size):
    _,_,dot,support = pair_data(pose,pairs,size)
    radii = np.ones(len(pose))
    radii[-1] = size
    ext = half_extent(pose[:,2,None])*radii[:,None]
    reach = np.max(abs(dot)-support,axis=1)
    return float(max(0.,-reach.min(),np.max(ext-pose[:,:2]),np.max(ext+pose[:,:2]-box)))


class CapacityLP:
    def __init__(self,pose,box,trust,size,override=None):
        self.pose,self.box = pose,box
        self.n = n = len(pose)
        self.pairs = cKDTree(pose[:,:2]).query_pairs(np.sqrt(2)*MAX_SCALE+2*trust+1e-7,
                                                    p=np.inf,output_type='ndarray')
        self.i,self.j = self.pairs.T
        _,_,dot,support = pair_data(pose,self.pairs,size)
        score = abs(dot)-support
        self.faces = score.argmax(axis=1)
        if override is not None:
            pair,face = override
            hit = np.flatnonzero((self.pairs==pair).all(axis=1))
            if len(hit):
                self.faces[hit[0]] = face
        rows = np.arange(len(self.pairs))
        self.sign = np.where(dot[rows,self.faces]>=0.,1.,-1.)
        self.owner = np.where(self.faces<2,self.i,self.j)
        self.opposite = np.where(self.faces<2,self.j,self.i)
        self.coords = pose[:,:2].T.ravel()
        self.scales = ((self.owner==n-1),(self.opposite==n-1))
        self.bounds = [(-trust,trust)]*(2*n)+[(.08,MAX_SCALE),(0.,.032)]
        self.cost = np.r_[np.zeros(2*n),-1.,max(25.,n**.5*2)]
        wall_lo = len(rows)+np.arange(2*n)
        wall_hi = wall_lo+2*n
        indexes = np.arange(2*n)
        all_rows = np.arange(len(rows)+4*n)
        self.rows = np.r_[rows,rows,rows,rows,rows,wall_lo,wall_hi,wall_lo,wall_hi,all_rows]
        self.cols = np.r_[self.i,self.j,n+self.i,n+self.j,np.full(len(rows),2*n),
                          indexes,indexes,np.full(4*n,2*n),np.full(len(all_rows),2*n+1)]

    def solve(self,angle,seconds=.9):
        n,i,j = self.n,self.i,self.j
        c,s = np.cos(angle),np.sin(angle)
        odd = self.faces%2!=0
        ux = np.where(odd,-s[self.owner],c[self.owner])*self.sign
        uy = np.where(odd,c[self.owner],s[self.owner])*self.sign
        diff = angle[j]-angle[i]
        reach = half_extent(diff)
        coefficient = .5*self.scales[0]+reach*self.scales[1]
        constant = .5*(~self.scales[0])+reach*(~self.scales[1])
        dx,dy = (self.pose[j,:2]-self.pose[i,:2]).T
        relative = ux*dx+uy*dy
        ext = np.tile(half_extent(angle),2)
        wall_coefficients = np.zeros(2*n)
        wall_coefficients[[n-1,2*n-1]] = ext[[n-1,2*n-1]]
        wall_constant = ext-wall_coefficients
        rhs = np.r_[relative-constant-CONTACT_GAP,self.coords-wall_constant,
                    self.box-self.coords-wall_constant]
        values = np.r_[ux,-ux,uy,-uy,coefficient,-np.ones(2*n),np.ones(2*n),
                       wall_coefficients,wall_coefficients,-np.ones(len(rhs))]
        matrix = coo_matrix((values,(self.rows,self.cols)),shape=(len(rhs),2*n+2)).tocsc()
        matrix.eliminate_zeros()
        with warnings.catch_warnings():
            warnings.filterwarnings('ignore',category=OptimizeWarning,message='Unrecognized options.*')
            result = linprog(self.cost,A_ub=matrix,b_ub=rhs,bounds=self.bounds,method='highs-ds',
                             options={'threads':1,'time_limit':seconds,'primal_feasibility_tolerance':1e-9,
                                      'dual_feasibility_tolerance':1e-9})
        self.status = result.status
        if not result.success:
            return None
        pose = self.pose.copy()
        pose[:,:2] += result.x[:2*n].reshape(2,n).T
        pose[:,2] = angle
        scale,elastic = result.x[-2:]
        cos_diff,sin_diff = np.cos(diff),np.sin(diff)
        derivatives = (-np.sign(cos_diff)*sin_diff+np.sign(sin_diff)*cos_diff)/2
        derivatives *= np.where(self.scales[1],scale,1.)
        dx,dy = (pose[j,:2]-pose[i,:2]).T
        turn = -uy*dx+ux*dy
        multiplier = -result.ineqlin.marginals
        weight = multiplier[:len(i)]
        gradient = np.bincount(i,weights=weight*(-derivatives-(self.faces<2)*turn),minlength=n)
        gradient += np.bincount(j,weights=weight*(derivatives-(self.faces>=2)*turn),minlength=n)
        wall = multiplier[len(i):].reshape(4,n).sum(axis=0)
        wall[-1] *= scale
        gradient += wall*(-np.sign(c)*s+np.sign(s)*c)/2
        return result.fun,gradient,pose,float(scale),float(elastic),weight


def next_faces(model,pose,scale,weight,limit):
    x,y,dot,support = pair_data(pose,model.pairs,scale)
    row = np.arange(len(model.pairs))
    base = model.faces
    gap = abs(dot)-support
    cross = x*y[row,base,None]-y*x[row,base,None]
    other = np.where(abs(cross)>.012,gap,-np.inf).argmax(axis=1)
    away = np.linalg.norm(pose[model.i,:2]-pose[-1,:2],axis=1)
    close = gap[row,base]<.015
    choices = np.flatnonzero(close&(gap[row,other]>-.23)&(away<4.2))
    order = np.argsort(-(weight[choices]+.02)/(.015+abs(gap[choices,other[choices]])),kind='stable')
    return [(model.pairs[k],int(other[k])) for k in choices[order[:limit]]]


def maximize(base,box,trust,size,iterations,override=None,wide=False):
    model = CapacityLP(base,box,trust,size,override)
    center = base[:,2].copy()
    near = np.linalg.norm(base[:,:2]-base[-1,:2],axis=1)<4.0
    free = near | (abs(center)>(.011 if wide else .045))
    start = center[free]
    widths = np.full(len(start),.11 if wide else .055)
    widths[-1] = .34
    tried = solved = 0
    best = None
    score = np.inf
    largest = None

    def objective(free_angles):
        nonlocal tried,solved,best,score,largest
        tried += 1
        angle = center.copy()
        angle[free] = free_angles
        result = model.solve(angle)
        if result is None:
            deviation = free_angles-start
            return 5.+float(deviation@deviation),2*deviation
        solved += 1
        value,gradient,pose,scale,elastic,_ = result
        actual = exact_residual(pose,model.pairs,box,scale)
        if actual<2e-8 and (largest is None or scale>largest[3]):
            largest = result
        if value<score:
            best,score = result,value
        return value,gradient[free]

    first = objective(start)
    if first[0]<5.:
        minimize(objective,start,jac=True,method='L-BFGS-B',bounds=list(zip(start-widths,start+widths,strict=True)),
                 options={'maxiter':iterations,'maxfun':5*iterations,'maxls':16,'ftol':3e-12,'gtol':4e-7})
    return model,largest if largest is not None else best,tried,solved


def trial(job):
    n,source,index,donor,new_tile,clearance,box,mode,iterations = job
    started = perf_counter()
    pose = np.vstack((donor,new_tile))
    trust = (.16,.275)[mode]
    scale = min(MAX_SCALE-1e-4,max(.13,clearance-.0015))
    model,result,calls,solved = maximize(pose,box,trust,scale,iterations,wide=bool(mode))
    best_res = None
    if result is not None:
        _,_,pose,scale,_,weight = result
        initial_scale = scale
        best_res = exact_residual(pose,model.pairs,box,scale)
        candidate = None
        for choice in [None,*next_faces(model,pose,scale,weight,2)]:
            other,alternative,count,success = maximize(pose,box,.15,initial_scale,max(4,iterations//2),choice,bool(mode))
            calls += count
            solved += success
            if alternative is None:
                continue
            _,_,trial_pose,trial_scale,_,_ = alternative
            violation = exact_residual(trial_pose,other.pairs,box,trial_scale)
            if (violation>2e-8,-trial_scale if violation<=2e-8 else violation) < (
                    best_res>2e-8,-scale if best_res<=2e-8 else best_res):
                candidate = trial_pose
                scale,best_res = trial_scale,violation
        if candidate is not None:
            pose = candidate
    row = n,source,index,mode,clearance,scale,best_res,calls,solved,perf_counter()-started
    return row,pose if result is not None else None


class FreeInsertion(Pressure):
    def __init__(self,path):
        super().__init__(path)
        self.int_pointer = ctypes.POINTER(ctypes.c_int)
        self.augmented = self.library.augmented_insertion
        self.augmented.argtypes = [self.pointer,ctypes.c_int,ctypes.c_double,ctypes.c_double,self.int_pointer,
                                   ctypes.c_int,self.pointer,ctypes.c_double,ctypes.c_double,ctypes.c_double,
                                   self.pointer,self.pointer]
        self.augmented.restype = ctypes.c_double

    def evaluate(self,pose,box,scale,pairs,multipliers,penalty,temperature,gap=CONTACT_GAP):
        gradient = np.empty(3*len(pose)+1)
        residual = np.empty_like(multipliers)
        value = self.augmented(pose.ctypes.data_as(self.pointer),len(pose),box,scale,
                               pairs.ctypes.data_as(self.int_pointer),len(pairs),
                               multipliers.ctypes.data_as(self.pointer),penalty,gap,temperature,
                               gradient.ctypes.data_as(self.pointer),residual.ctypes.data_as(self.pointer))
        return value,gradient,residual


def augmented_trial(job,library):
    n,source,index,donor,new_tile,clearance,box,mode,iterations = job
    started = perf_counter()
    native = FreeInsertion(library)
    frame = np.vstack((donor,new_tile))
    move = (.23,.43)[mode]
    pairs = cKDTree(frame[:,:2]).query_pairs(np.sqrt(2)*MAX_SCALE+2*move+1e-7,
                                             p=np.inf,output_type='ndarray').astype(np.int32)
    amplitude = np.tile([move,move,.19 if not mode else .30],n)
    amplitude[-1] = .48
    scale_unit = 3.
    lower = np.r_[frame.ravel()-amplitude,.08*scale_unit]
    upper = np.r_[frame.ravel()+amplitude,MAX_SCALE*scale_unit]
    initial = min(MAX_SCALE-1e-4,max(.13,clearance-.0015))
    state = np.r_[frame.ravel(),initial*scale_unit]
    multipliers = np.zeros(len(pairs)+4*n)
    penalty = (55.,19.)[mode]
    last = np.inf
    options = []
    evaluated = completed = 0
    for stage,tau in enumerate((.002,.0008,.00022,.00006,0.,0.,0.,0.,0.,0.,0.)):
        def loss(state):
            pose = state[:-1].reshape(n,3)
            scale = state[-1]/scale_unit
            energy,gradient,_ = native.evaluate(pose,box,scale,pairs,multipliers,penalty,tau)
            gradient[-1] = (gradient[-1]-1.)/scale_unit
            return energy-scale,gradient

        result = minimize(loss,state,jac=True,method='L-BFGS-B',bounds=list(zip(lower,upper,strict=True)),
                          options={'maxiter':160 if stage<4 else 320,'maxls':32,'ftol':5e-17,'gtol':3e-9})
        state = result.x
        evaluated += int(result.nfev)
        completed += 1
        pose = state[:-1].reshape(n,3)
        scale = state[-1]/scale_unit
        _,_,residual = native.evaluate(pose,box,scale,pairs,multipliers,penalty,tau)
        violation = exact_residual(pose,pairs,box,scale)
        if stage>=3:
            options.append((scale,violation,pose))
        multipliers = np.maximum(0.,multipliers+penalty*residual)
        if violation>max(last*.74,5e-8):
            penalty = min(penalty*3.1,90000.)
        last = violation

    options.sort(key=lambda item:-item[0]+7*item[1])
    certificates = []
    for scale,_,pose in options[:3]:
        model = CapacityLP(pose,box,.115,scale)
        fit = model.solve(pose[:,2],seconds=1.5)
        evaluated += 1
        if fit is not None:
            _,_,closed,actual,_,_ = fit
            certificates.append((actual,exact_residual(closed,model.pairs,box,actual),closed))
    scale,residual,pose = min([*options,*certificates],key=lambda x:(x[1]>2e-8,-x[0] if x[1]<=2e-8 else x[1]))
    row = n,source,index,mode,clearance,scale,residual,evaluated,completed,perf_counter()-started
    return row,pose


def existing_sites(pose,box,limit):
    model = Contacts(pose,.09)
    optimum = model.lp(1.5)
    n = len(pose)
    weights = np.zeros(n)
    if optimum.success:
        dual = abs(optimum.ineqlin.marginals)
        weights = (np.bincount(model.i,weights=dual[:len(model.i)],minlength=n)+
                   np.bincount(model.j,weights=dual[:len(model.i)],minlength=n))
        weights += dual[len(model.i):].reshape(4,n).sum(axis=0)
    near = []
    anchors = []
    for tile in np.argsort(-weights,kind='stable'):
        coordinate = pose[tile,:2]
        if any(np.linalg.norm(coordinate-center)<1.17 for center in anchors):
            continue
        anchors.append(coordinate)
        order = np.r_[np.delete(np.arange(n),tile),tile]
        placed = pose[order]
        capacity = CapacityLP(placed,box,.19,.98)
        solution = capacity.solve(placed[:,2],seconds=2.)
        if solution is not None:
            _,_,closed,scale,elastic,_ = solution
            error = exact_residual(closed,capacity.pairs,box,scale)
            near.append((int(tile),scale,error,elastic,closed))
        if len(anchors)>=2*limit+5:
            break
    return sorted(near,key=lambda entry:(entry[2]>2e-8,-entry[1],entry[2],entry[3]))[:limit]


def check_fixed_contacts(folder, workers):
    specs = {int(row['n']):float(row['published_side'])-3e-7 for row in targets()}
    original = {n:np.asarray(coords,dtype=float) for n,coords in groups(ROOT/'incumbent.csv')}
    with (folder/'trials.csv').open(newline='',encoding='utf-8') as file:
        rows = csv.DictReader(file)
        slots = sorted({(int(row['n']),int(row['donor'].removeprefix('incumbent_tile_'))) for row in rows})

    def check(job):
        (n,tile),trust,hint = job
        order = np.r_[np.delete(np.arange(n),tile),tile]
        box = specs[n]
        pose = recenter(original[n][order],box)
        model = CapacityLP(pose,box,trust,hint)
        model.bounds[-1] = (0.,0.)
        result = model.solve(pose[:,2],seconds=3.)
        state = dict(n=n,tile=tile,trust=trust,face_hint=hint,status=int(model.status))
        if result is not None:
            _,_,closed,scale,_,_ = result
            state.update(scale=scale,exact_residual=exact_residual(closed,model.pairs,box,scale))
            if scale>=1.:
                state['official'] = evaluate_transports(n,decimal_rows(closed))
        return state

    with ThreadPoolExecutor(max_workers=workers) as pool:
        checks = list(pool.map(check,product(slots,(.16,.275),(.13,.98))))
    (folder/'hard_checks.json').write_text(json.dumps(checks,indent=2)+'\n',encoding='utf-8')
    print(f'{len(checks)} fixed-contact LPs, {sum(c["status"]==2 for c in checks)} infeasible',flush=True)


def run(args):
    specs = {int(row['n']):row for row in targets()}
    chosen = set(args.sizes or specs)
    if chosen-specs.keys():
        raise ValueError('Select sizes from the Temp 5 targets')
    originals = dict(groups(ROOT/('incumbent.csv' if args.existing else 'predecessors.csv')))
    work = []
    for n in sorted(chosen):
        box = float(specs[n]['published_side'])-3e-7
        if args.existing:
            pose = recenter(np.asarray(originals[n],dtype=float),box)
            for tile,scale,_,_,closed in existing_sites(pose,box,args.centers):
                for mode in (0,1):
                    work.append((n,f'incumbent_tile_{tile}',len(work),closed[:-1],closed[-1],scale,
                                 box,mode,args.iterations))
            continue
        _,_,fault = next(load(ROOT/'fault_chain'/f'seeds_{n}.txt'))
        sources = [('predecessor',np.asarray(originals[n-1],dtype=float)),('fault_chain',fault)]
        used = set()
        for label,donor in sources:
            centered = recenter(donor,box)
            key = signature(centered)
            if key in used:
                continue
            used.add(key)
            for gap,site in cavities(centered,box,args.centers,spacing=1.35):
                for mode in (0,1):
                    work.append((n,label,len(work),centered,site,gap,box,mode,args.iterations))
    args.output.mkdir(parents=True,exist_ok=False)
    estimates = {n:[] for n in chosen}
    incumbent = {n:Decimal(specs[n]['incumbent_side']) for n in chosen}
    winners = {}
    verified = []
    library = args.library.resolve()

    def record(n,index,stage,pose):
        coords = list(decimal_rows(pose))
        checks = evaluate_transports(n,coords)
        verified.append({'n':n,'index':index,'stage':stage,'checks':checks})
        values = [checks[k]['side'] for k in ('decimal','float64_round_trip')]
        if all(values):
            best = max(map(Decimal,values))
            save_candidates(args.output/f'closest_{n}_{index}_{stage}.csv',{n:coords})
            if best<incumbent[n]:
                incumbent[n] = best
                winners[n] = coords
                save_candidates(args.output/'verified_improvements.csv',winners)
                print(f'n={n}: v20 and round trip accept side {best}',flush=True)

    with ProcessPoolExecutor(max_workers=args.workers) as pool, \
            (args.output/'trials.csv').open('x',encoding='utf-8',newline='') as file:
        writer = csv.writer(file,lineterminator='\n')
        fields = ('lp_calls','lp_successes') if args.method=='lp' else ('evaluations','penalty_stages')
        writer.writerow(('n','donor','index','profile', 'initial_scale' if args.existing else 'static_capacity',
                         'optimized_scale','exact_residual',
                         *fields,'seconds'))
        if args.method=='lp':
            futures = [pool.submit(trial,job) for job in work]
        else:
            augmented = args.augmented_library.resolve()
            futures = [pool.submit(augmented_trial,job,augmented) for job in work]
        for done,future in enumerate(as_completed(futures),1):
            row,pose = future.result()
            writer.writerow(row)
            file.flush()
            n,_,index,_,_,scale,residual,*_ = row
            if pose is not None:
                estimates[n].append((row,pose))
                if scale>=1. and residual<2e-8:
                    opened = open_clearances(pose)
                    if opened is not None:
                        record(n,index,'unit',opened)
            if done%8==0 or done==len(work):
                print(f'Finished {done}/{len(work)} optimized insertion sites',flush=True)
        futures = []
        for n,seeds in estimates.items():
            target = float(specs[n]['published_side'])
            sorted_seeds = sorted(seeds,key=lambda entry:(entry[0][6]>2e-8,-entry[0][5]))
            for row,pose in sorted_seeds[:args.finalists]:
                futures.append(pool.submit(refine,library,row[:3],pose,target,float(incumbent[n])))
        for future in as_completed(futures):
            row,pose,_ = future.result()
            if pose is not None:
                record(row[0],row[2],'refit',pose)
    summary = {'method':args.method,'existing':args.existing,'starts':len(work),'refits':len(futures),'verified':verified,
               'best_side':{n:str(side) for n,side in incumbent.items()}}
    (args.output/'result.json').write_text(json.dumps(summary,indent=2)+'\n',encoding='utf-8')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output',type=Path)
    parser.add_argument('--library',type=Path,default=Path('autoresearch/temp1/pressure.dll'))
    parser.add_argument('--augmented-library',type=Path,default=ROOT/'insertion_augmented.dll')
    parser.add_argument('--method',choices=('lp','augmented'),default='lp')
    parser.add_argument('--existing',action='store_true')
    parser.add_argument('--hard-check',action='store_true',help='Retest a saved --existing run with zero overlap slack')
    parser.add_argument('--centers',type=int,default=4)
    parser.add_argument('--iterations',type=int,default=9)
    parser.add_argument('--finalists',type=int,default=3)
    parser.add_argument('--workers',type=int,default=4)
    parser.add_argument('--sizes',nargs='+',type=int)
    args = parser.parse_args()
    if min(args.centers,args.iterations,args.finalists,args.workers)<1:
        parser.error('Positive search budgets are required')
    if args.hard_check:
        check_fixed_contacts(args.output,args.workers)
    else:
        run(args)
