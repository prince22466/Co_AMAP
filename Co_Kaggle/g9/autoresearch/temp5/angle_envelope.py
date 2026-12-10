"""Optimize angles through the duals of an exact translation LP."""

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import csv
from decimal import Decimal
import json
from pathlib import Path
from time import perf_counter
import warnings

import numpy as np
from scipy.optimize import OptimizeWarning, linprog, minimize
from scipy.sparse import coo_matrix

from autoresearch.common.geometry import groups, save_candidates
from autoresearch.common.polish import decimal_rows, half_extent, normalize, pair_geometry, spans
from autoresearch.temp4.tighten_roundtrip import evaluate_transports
from autoresearch.temp5.contact_duals import GAP, choices, open_clearances
from autoresearch.temp5.setup import ROOT, targets


class AngleEnvelope:
    def __init__(self,pose,trust,branch=None,allowances=None,*,branches=(),flip_depth=.012,warm=False):
        self.base = pose
        self.n = n = len(pose)
        self.side = float(max(spans(pose)))
        plans = [*branches] if branch is None else [branch,*branches]
        radius = max(np.sqrt(2)+2*trust,max((abs(pose[a,:2]-pose[b,:2]).max() for a,b,*_ in plans),default=0.))
        i,j,_,_,_,_,dot,_,support = pair_geometry(pose,radius+1e-7)
        face = abs(dot).argmax(axis=1)
        signed = np.where(dot>=0.,1.,-1.)
        orient = signed[np.arange(len(i)),face]
        reversed_faces = []
        for branch in plans:
            a,b,alternate,primary = branch
            which = int(np.flatnonzero((i==a)&(j==b))[0])
            face[which] = alternate
            orient[which] = signed[which,alternate]
            if flip_depth is not None:
                # Reverse the old half-space so a chosen switch opens a new path.
                reversed_faces.append((a,b,primary,-signed[which,primary]))
        if reversed_faces:
            a,b,primary,sign = np.asarray(reversed_faces).T
            i,j = np.r_[i,a.astype(int)],np.r_[j,b.astype(int)]
            face,orient = np.r_[face,primary.astype(int)],np.r_[orient,sign]
        self.i,self.j,self.face,self.sign = i,j,face,orient
        m = len(i)
        self.support_sign = np.ones(m)
        self.offset = np.full(m,GAP)
        if allowances:
            self.offset -= np.asarray([allowances.get((a,b),0.) for a,b in zip(i,j)])
        if reversed_faces:
            self.support_sign[-len(reversed_faces):] = -1.
            self.offset[-len(reversed_faces):] = flip_depth
        self.bounds = [(-trust,trust)]*(2*n)+[(-.075,.23),(0.,.15)]
        self.cost = np.r_[np.zeros(2*n),1.,float(n)]
        pair = np.arange(m)
        slab = np.arange(2*n)
        lower = m+slab
        upper = lower+2*n
        all_rows = np.arange(m+4*n)
        self.row = np.r_[pair,pair,pair,pair,lower,upper,upper,all_rows]
        self.col = np.r_[i,j,n+i,n+j,slab,slab,np.full(2*n,2*n),np.full(len(all_rows),2*n+1)]
        self.basis = None
        self.solver = None
        self.simplex_iterations = 0
        if warm:
            from highspy import Highs

            self.solver = Highs()
            settings = (('output_flag',False),('threads',1),('time_limit',1.5),('solver','simplex'),
                        ('primal_feasibility_tolerance',1e-9),('dual_feasibility_tolerance',1e-9))
            for name,value in settings:
                self.solver.setOptionValue(name,value)

    def translation(self,matrix,rhs):
        if self.solver is None:
            with warnings.catch_warnings():
                warnings.filterwarnings('ignore',category=OptimizeWarning,message='Unrecognized options.*')
                outcome = linprog(self.cost,A_ub=matrix,b_ub=rhs,bounds=self.bounds,method='highs-ds',
                                  options={'threads':1,'time_limit':1.5,'primal_feasibility_tolerance':1e-9,
                                           'dual_feasibility_tolerance':1e-9})
            self.simplex_iterations += max(0,outcome.nit or 0)
            if outcome.success:
                return outcome.fun,outcome.x,outcome.ineqlin.marginals
            return None

        from highspy import HighsLp, HighsModelStatus, MatrixFormat

        lp = HighsLp()
        lp.num_row_,lp.num_col_ = matrix.shape
        lp.col_cost_ = self.cost
        lp.col_lower_,lp.col_upper_ = np.asarray(self.bounds).T
        lp.row_lower_ = np.full(len(rhs),-np.inf)
        lp.row_upper_ = rhs
        lp.a_matrix_.format_ = MatrixFormat.kColwise
        lp.a_matrix_.start_,lp.a_matrix_.index_,lp.a_matrix_.value_ = matrix.indptr,matrix.indices,matrix.data
        self.solver.passModel(lp)
        if self.basis is not None:
            self.solver.setBasis(self.basis)
        self.solver.run()
        self.simplex_iterations += max(0,self.solver.getInfo().simplex_iteration_count)
        if self.solver.getModelStatus()!=HighsModelStatus.kOptimal:
            self.basis = None
            return None
        self.basis = self.solver.getBasis()
        values = self.solver.getSolution()
        return self.solver.getObjectiveValue(),np.asarray(values.col_value),np.asarray(values.row_dual)

    def solve(self,angle):
        base,n,i,j = self.base,self.n,self.i,self.j
        c,s = np.cos(angle),np.sin(angle)
        axis_owner = np.where(self.face<2,i,j)
        axis_y = self.face%2!=0
        ux = np.where(axis_y,-s[axis_owner],c[axis_owner])*self.sign
        uy = np.where(axis_y,c[axis_owner],s[axis_owner])*self.sign
        delta = angle[j]-angle[i]
        dc,ds = np.cos(delta),np.sin(delta)
        support = (1+abs(dc)+abs(ds))/2
        faces = ux*(base[j,0]-base[i,0])+uy*(base[j,1]-base[i,1])-self.support_sign*support-self.offset
        coords = base[:,:2].T.ravel()
        half = np.tile(half_extent(angle),2)
        rhs = np.r_[faces,coords-half,self.side-coords-half]
        values = np.r_[ux,-ux,uy,-uy,-np.ones(2*n),np.ones(2*n),-np.ones(2*n),-np.ones(len(rhs))]
        matrix = coo_matrix((values,(self.row,self.col)),shape=(len(rhs),2*n+2)).tocsc()
        outcome = self.translation(matrix,rhs)
        if outcome is None:
            return None
        loss,solution,dual = outcome
        pose = base.copy()
        pose[:,:2] += solution[:2*n].reshape(2,n).T
        pose[:,2] = angle
        dx,dy = (pose[j,:2]-pose[i,:2]).T
        rotation = -dx*uy+dy*ux
        derivative = self.support_sign*(-np.sign(dc)*ds+np.sign(ds)*dc)/2
        multipliers = -dual
        weight = multipliers[:len(i)]
        pressure = np.bincount(i,weights=weight*(-derivative-(self.face<2)*rotation),minlength=n)
        pressure += np.bincount(j,weights=weight*(derivative-(self.face>=2)*rotation),minlength=n)
        wall_weight = multipliers[len(i):].reshape(4,n).sum(axis=0)
        pressure += wall_weight*(-np.sign(c)*s+np.sign(s)*c)/2
        return self.side+loss,pressure,pose,float(solution[-1])


def optimize(job):
    n,index,label,base,branch,layer,iterations = job
    clock = perf_counter()
    model = AngleEnvelope(base,.15 if branch is None else .22,branch)
    old_angles = base[:,2].copy()
    free = abs(old_angles)>.016
    if branch is not None:
        center = base[list(branch[:2]),:2].mean(axis=0)
        nearby = np.linalg.norm(base[:,:2]-center,axis=1)<2.9
        free = free | nearby
    if layer:
        free |= abs(old_angles)>.0009
    angle = old_angles[free].copy()
    trust = .043 if layer else .019
    best_side = np.inf
    best = None
    tried = 0
    starts = 0
    first_side = None
    smallest_slack = None

    def objective(free_angles):
        nonlocal tried,best_side,best,starts,first_side,smallest_slack
        tried += 1
        current = old_angles.copy()
        current[free] = free_angles
        solved = model.solve(current)
        if solved is None:
            distance = free_angles-angle
            return model.side+.25+float(distance@distance),2*distance
        loss,gradient,pose,elastic = solved
        starts += 1
        if smallest_slack is None or elastic<smallest_slack:
            smallest_slack = elastic
        if elastic<.002:
            safe = open_clearances(pose)
            if safe is not None:
                candidate = float(max(spans(safe)))
                if first_side is None:
                    first_side = candidate
                if candidate<best_side:
                    best_side,best = candidate,safe
        return loss,gradient[free]

    # Evaluate the unperturbed contact model as a control even if the angle vector is empty.
    objective(angle)
    if len(angle):
        if layer:
            rng = np.random.default_rng(n*319+index)
            warm = angle + rng.uniform(-.0038,.0038,len(angle))
        else:
            warm = angle
        minimize(objective,warm,jac=True,method='L-BFGS-B',bounds=list(zip(angle-trust,angle+trust,strict=True)),
                 options={'maxiter':iterations,'maxfun':8*iterations,'maxls':16,'ftol':2e-13,'gtol':3e-8})
    row = n,index,label,branch,layer,int(free.sum()),tried,starts,first_side,best_side,smallest_slack,perf_counter()-clock
    return row,best


def run(args):
    specs = {int(row['n']):row for row in targets()}
    chosen = set(args.sizes or specs)
    if chosen-specs.keys():
        raise ValueError('Select sizes from the Temp 5 targets')
    original = {} if args.only_seeds else dict(groups(ROOT/'incumbent.csv'))
    external = {n:[] for n in chosen}
    for path in args.seeds:
        for n,rows in groups(path):
            if n in external:
                external[n].append((path.stem,rows))
    jobs = []
    for n in sorted(chosen):
        sources = external[n].copy()
        if not args.only_seeds:
            sources.insert(0,('incumbent',original[n]))
        for folder in (() if args.only_seeds else ('contact_duals','rotating_contacts')):
            directory = ROOT/folder
            options = []
            for path in directory.glob(f'closest_{n}_*.csv'):
                rows = dict(groups(path))[n]
                pose = np.asarray(rows,dtype=float)
                options.append((max(spans(pose)),path.stem,rows))
            if options:
                _,label,rows = min(options,key=lambda item:item[:2])
                sources.append((folder+'_'+label,rows))
        for label,rows in sources:
            base = normalize(np.asarray(rows,dtype=float))
            alternatives = [None,*choices(base,args.branches)] if label=='incumbent' else [None]
            for branch in alternatives:
                for layer in (False,True):
                    jobs.append((n,len(jobs),label,base,branch,layer,args.iterations))
    if not jobs:
        raise ValueError('No matching complete seed layouts')
    args.output.mkdir(parents=True,exist_ok=False)
    screened = {n:[] for n in chosen}
    with ProcessPoolExecutor(max_workers=args.workers) as pool, \
            (args.output/'trials.csv').open('x',encoding='utf-8',newline='') as file:
        writer = csv.writer(file,lineterminator='\n')
        writer.writerow(('n','index','source','forced_contact','perturbed','free_angles','lp_calls','lp_successes',
                         'first_side','best_side','minimum_elastic_slack','seconds'))
        futures = [pool.submit(optimize,job) for job in jobs]
        for done,future in enumerate(as_completed(futures),1):
            row,pose = future.result()
            writer.writerow(row)
            file.flush()
            if pose is not None:
                screened[row[0]].append((row,pose))
            if done%8==0 or done==len(jobs):
                print(f'Finished {done}/{len(jobs)} angle-envelope searches',flush=True)
    best = {n:Decimal(specs[n]['incumbent_side']) for n in chosen}
    verified = []
    winners = {}
    for n,trials in screened.items():
        for row,pose in sorted(trials,key=lambda entry:entry[0][9])[:args.finalists]:
            coords = list(decimal_rows(pose))
            checks = evaluate_transports(n,coords)
            verified.append({'n':n,'index':row[1],'source':row[2],'checks':checks})
            values = [checks[k]['side'] for k in ('decimal','float64_round_trip')]
            if all(values):
                accepted = max(map(Decimal,values))
                save_candidates(args.output/f'closest_{n}_{row[1]}.csv',{n:coords})
                if accepted<best[n]:
                    best[n] = accepted
                    winners[n] = coords
                    save_candidates(args.output/'verified_improvements.csv',winners)
                    print(f'n={n}: v20 and round trip accept side {accepted}',flush=True)
    result = {'starts':len(jobs),'verified':verified,'best_side':{n:str(side) for n,side in best.items()}}
    (args.output/'result.json').write_text(json.dumps(result,indent=2)+'\n',encoding='utf-8')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output',type=Path)
    parser.add_argument('--sizes',nargs='+',type=int)
    parser.add_argument('--workers',type=int,default=4)
    parser.add_argument('--branches',type=int,default=2)
    parser.add_argument('--iterations',type=int,default=22)
    parser.add_argument('--finalists',type=int,default=3)
    parser.add_argument('--seeds',type=Path,nargs='+',default=())
    parser.add_argument('--only-seeds',action='store_true')
    args = parser.parse_args()
    if min(args.branches,args.iterations,args.finalists,args.workers)<1:
        parser.error('Positive search budgets are required')
    run(args)
