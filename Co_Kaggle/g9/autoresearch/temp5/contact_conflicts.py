"""Use infeasible contact chains to bound the number of fixed-angle removals."""

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import json
import math
from pathlib import Path
import warnings

import numpy as np
from scipy.optimize import Bounds, LinearConstraint, OptimizeWarning, linprog, milp
from scipy.sparse import coo_matrix, hstack

from autoresearch.common.geometry import groups, save_candidates
from autoresearch.common.polish import decimal_rows
from autoresearch.temp4.tighten_roundtrip import evaluate_transports
from autoresearch.temp5.contact_removals import fixed_system
from autoresearch.temp5.refit import float_side
from autoresearch.temp5.setup import ROOT, targets


TOLERANCE = 2e-8


class ContactConflicts:
    def __init__(self, pose, dimensions, trust):
        fixed,geometry,self.room = fixed_system(pose,dimensions,trust)
        self.trust = trust
        self.pose = fixed.source
        self.matrix = hstack((geometry,-np.ones((len(self.room),1))),format='csr')
        wall = np.tile(np.arange(fixed.n),4)
        self.endpoints = np.column_stack((np.r_[fixed.i,wall],np.r_[fixed.j,wall]))
        self.cost = np.r_[np.zeros(2*fixed.n),1.]
        self.bounds = [(-trust,trust)]*(2*fixed.n)+[(0.,None)]
        self.probes = 0
        self.failures = 0

    def phase(self, rows):
        problem = dict(A_ub=self.matrix[rows],b_ub=self.room[rows],bounds=self.bounds)
        with warnings.catch_warnings():
            warnings.filterwarnings('ignore',category=OptimizeWarning,message='Unrecognized options.*')
            for method in ('highs-ds','highs-ipm'):
                self.probes += 1
                fixed = linprog(self.cost,**problem,method=method,
                                options=dict(threads=1,primal_feasibility_tolerance=1e-9))
                if fixed.success:
                    return fixed
                self.failures += 1
        return None

    def certificates(self, removed, breadth):
        n = len(self.pose)
        blocked = np.zeros(n,dtype=bool)
        blocked[removed] = True
        remaining = np.flatnonzero(~blocked[self.endpoints].any(axis=1))
        cores = []
        for _ in range(breadth):
            phase = self.phase(remaining)
            if phase is None:
                return cores,None
            if phase.fun<=TOLERANCE:
                if cores:
                    return cores,None
                if phase.fun>=2e-9:
                    return cores,None
                layout = self.pose.copy()
                layout[:,:2] += phase.x[:-1].reshape(2,n).T
                return cores,layout
            mask = abs(phase.ineqlin.marginals)>1e-10
            used = remaining[mask]
            check = self.phase(used) if len(used) else None
            if check is None or check.fun<=TOLERANCE:
                mask = np.ones(len(remaining),dtype=bool)
                used = remaining
            cores.append(np.unique(self.endpoints[used]))
            remaining = remaining[~mask]
        return cores,None


def covering(cores, n, seconds):
    sizes = [len(c) for c in cores]
    ids = np.repeat(np.arange(len(cores)),sizes)
    matrix = coo_matrix((np.ones(len(ids)),(ids,np.concatenate(cores))),shape=(len(cores),n)).tocsc()
    with warnings.catch_warnings():
        warnings.filterwarnings('ignore',category=RuntimeWarning,message='Unrecognized options.*')
        result = milp(np.ones(n),integrality=np.ones(n),bounds=Bounds(np.zeros(n),np.ones(n)),
                      constraints=LinearConstraint(matrix,1.,np.inf),
                      options=dict(time_limit=seconds,threads=1,mip_rel_gap=0.))
    if result.x is None:
        return None,0
    bound = getattr(result,'mip_dual_bound',0.) or 0.
    return np.flatnonzero(result.x>.5), math.ceil(bound-1e-8)


def diagnose(job):
    n,pose,target,incumbent,mode,rounds,breadth,seconds = job
    dimensions = (target if 'x' in mode else incumbent+2e-6,
                  target if 'y' in mode else incumbent+2e-6)
    search = ContactConflicts(pose,dimensions,.24)
    trace = []
    removed = np.empty(0,dtype=int)
    cores = []
    lower = 0
    result = None
    for step in range(rounds):
        added,layout = search.certificates(removed,breadth)
        if layout is not None:
            result = layout
            break
        if not added:
            break
        cores.extend(added)
        next_removed,bound = covering(cores,len(pose),seconds)
        lower = max(lower,bound)
        trace.append(dict(step=step+1,probes=search.probes,lower=lower,added=[c.tolist() for c in added],
                          selected=None if next_removed is None else next_removed.tolist()))
        if next_removed is None:
            break
        removed = next_removed
    details = dict(n=n,mode=mode,dimensions=dimensions,probes=search.probes,failures=search.failures,lower=lower,
                   removals=removed.tolist() if result is not None else None,trace=trace)
    return details,result


def control():
    line = np.array([[.5,.5,0.],[1.5,.5,0.],[2.5,.5,0.]])
    audit,pose = diagnose((3,line,2.95,3.,'x',8,3,2.))
    assert audit['lower']==len(audit['removals'])==1 and pose is not None
    grid = np.array([(x+.5,y+.5,0.) for x in range(3) for y in range(3)])
    audit,pose = diagnose((9,grid,2.95,3.,'xy',26,5,2.))
    assert audit['lower']==len(audit['removals'])==5 and pose is not None


def run(args):
    control()
    base = dict(groups(ROOT/'incumbent.csv'))
    specs = {int(row['n']):row for row in targets() if int(row['n']) in args.sizes}
    args.output.mkdir(parents=True,exist_ok=False)
    reports = []
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        pending = []
        for n,spec in specs.items():
            pose = np.asarray(base[n],dtype=float)
            target = float(spec['published_side'])-1.6e-6
            incumbent = float(spec['incumbent_side'])
            for mode in ('x','y','xy'):
                pending.append(pool.submit(diagnose,(n,pose,target,incumbent,mode,args.rounds,
                                                     args.breadth,args.seconds)))
        for future in as_completed(pending):
            report,pose = future.result()
            n,mode,removed = report['n'],report['mode'],report['removals']
            if mode=='xy' and pose is not None and len(removed)<n:
                side,safe = float_side(np.delete(pose,removed,axis=0))
                if safe is not None and side<float(specs[n]['published_side']):
                    rows = list(decimal_rows(safe))
                    checks = evaluate_transports(len(rows),rows)
                    report['checks'] = checks
                    if all(check['side'] for check in checks.values()):
                        save_candidates(args.output/f'partial_{n}_{mode}.csv',{len(rows):rows})
            reports.append(report)
            print(f"n={n} {mode}, {report['probes']} LPs, removal lower bound {report['lower']}, "
                  f"feasible deletions {len(removed) if removed is not None else 'unresolved'}",flush=True)
            path = args.output/'result.json'
            path.write_text(json.dumps(sorted(reports,key=lambda r:(r['n'],r['mode'])),indent=2)+'\n',
                            encoding='utf-8')


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output',type=Path)
    parser.add_argument('--sizes',nargs='+',choices=(456,738,794),default=[456,738,794],type=int)
    parser.add_argument('--rounds',type=int,default=32)
    parser.add_argument('--breadth',type=int,default=6)
    parser.add_argument('--seconds',type=float,default=1.5)
    parser.add_argument('--workers',type=int,default=3)
    args = parser.parse_args()
    if min(args.rounds,args.breadth,args.seconds,args.workers)<=0:
        parser.error('Use positive search budgets')
    run(args)
