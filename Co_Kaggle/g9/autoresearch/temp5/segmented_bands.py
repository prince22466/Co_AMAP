"""Move sections of a tilted band as rigid groups before freeing the entire layout."""

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import csv
from decimal import Decimal
import json
from pathlib import Path

import numpy as np
from scipy.optimize import minimize

from autoresearch.common.geometry import groups, save_candidates
from autoresearch.common.polish import decimal_rows, normalize, spans, try_step
from autoresearch.temp2.insertion_relax import insertions
from autoresearch.temp2.search_gpu import Pressure, recenter
from autoresearch.temp4.tighten_roundtrip import evaluate_transports
from autoresearch.temp5.band_corridors import component_indices
from autoresearch.temp5.refit import assess, float_side
from autoresearch.temp5.setup import ROOT, targets


def split_bands(predecessor, pieces):
    result = []
    for band in component_indices(predecessor):
        xy = predecessor[band,:2]
        _, _, principal = np.linalg.svd(xy-xy.mean(axis=0),full_matrices=False)
        order = np.argsort(xy@principal[0],kind='stable')
        result.extend(part for part in np.array_split(band[order],min(pieces,len(band)//5)) if len(part))
    return result


class Sections:
    def __init__(self, base, bands):
        self.seed = base
        self.n = len(base)
        self.bands = len(bands)
        self.members = np.concatenate(bands)
        self.labels = np.repeat(np.arange(len(bands)),[len(band) for band in bands])
        self.centers = np.array([base[band,:2].mean(axis=0) for band in bands])
        self.relative = base[self.members,:2] - self.centers[self.labels]
        self.free = np.setdiff1d(np.arange(len(base)),self.members)
        self.angles = self.free[(abs(base[self.free,2])>.06)|(self.free==len(base)-1)]
        self.cut1 = 3 * self.bands
        self.cut2 = self.cut1 + 2 * len(self.free)
        self.start = np.r_[np.zeros(self.cut1),base[self.free,:2].ravel(),base[self.angles,2]]

    def decode(self, state):
        tr = state[:self.cut1].reshape(-1,3)
        displacement, angle = tr[self.labels,:2], tr[self.labels,2]
        c,s = np.cos(angle),np.sin(angle)
        x,y = self.relative.T
        rotated = np.column_stack((c*x-s*y,s*x+c*y))
        pose = self.seed.copy()
        pose[self.members,:2] = rotated + self.centers[self.labels] + displacement
        pose[self.members,2] += angle
        pose[self.free,:2] = state[self.cut1:self.cut2].reshape(-1,2)
        pose[self.angles,2] = state[self.cut2:]
        return pose,rotated

    def objective(self, native, state, box):
        pose,rotated = self.decode(state)
        loss, grad, _ = native.objective(pose.ravel(),self.n,box)
        grad = grad.reshape(-1,3)
        x,y,a = grad[self.members].T
        tx,ty = rotated.T
        collective = np.column_stack([np.bincount(self.labels,weights=w,minlength=self.bands)
                                      for w in (x,y,a-x*ty+y*tx)])
        return loss,np.r_[collective.ravel(),grad[self.free,:2].ravel(),grad[self.angles,2]]


def solve(library, req):
    n,index,target,before,seed,parts,direction = req
    native = Pressure(library)
    box = target + .032
    seed = recenter(seed,box)
    model = Sections(seed,parts)
    state = model.start.copy()
    near = np.argmin(np.sum((model.centers-seed[-1,:2])**2,axis=1))
    offset = model.centers[near]-seed[-1,:2]
    tangent = offset[::-1]*[-1,1]/max(.1,np.linalg.norm(offset))
    state[3*near:3*near+2] += direction*.18*tangent
    state[3*near+2] = direction*.048
    for aim,limit in ((box,420),(target+.009,470),(target,620)):
        result = minimize(lambda v:model.objective(native,v,aim),state,method='L-BFGS-B',jac=True,
                          bounds=[(-.45,.45),(-.45,.45),(-.22,.22)]*model.bands +
                                 [(None,None)]*(len(state)-model.cut1),
                          options={'maxiter':limit,'ftol':1e-16,'gtol':1e-10,'maxls':30})
        state = result.x
    grouped,_ = model.decode(state)
    _, (group_residual,_) = assess(native,grouped,target)
    released = native.repair(grouped,target,1200)
    pose,(violation,loss) = assess(native,released,target)
    side, safe = float_side(pose)
    if safe is not None and side < before+.016:
        for angle in (.007,.003,.0015):
            safe = try_step(normalize(safe),angle,release_upright=True,method='highs-ipm')
        side = float(max(spans(safe)))
    return (n,index,len(parts),direction,group_residual,violation,loss,side),safe,pose


def gradient_control(library, seed):
    native = Pressure(library)
    bands = split_bands(seed[:-1],3)
    # Make the pressure differentiable away from ties and compare the collective derivative.
    rng = np.random.default_rng(8731)
    noisy = seed+rng.uniform(-.002,.002,size=seed.shape)
    model = Sections(noisy,bands)
    x = model.start.copy()
    x[2] = .014
    level = float(max(spans(seed)))-.012
    _, analytic = model.objective(native,x,level)
    for j in (0,1,2):
        delta = np.zeros(len(x)); delta[j] = 2e-7
        change = (model.objective(native,x+delta,level)[0]-model.objective(native,x-delta,level)[0])/(4e-7)
        if not np.isclose(analytic[j],change,atol=2e-6):
            raise RuntimeError(f'Group gradient mismatch: {analytic[j]} versus {change}')


def run(args):
    predecessors = dict(groups(ROOT/'predecessors.csv'))
    specs = {int(row['n']):row for row in targets()}
    jobs = []
    for n,row in specs.items():
        target,before = float(row['published_side']),float(row['incumbent_side'])
        seed_bank = list(insertions(recenter(np.asarray(predecessors[n-1],dtype=float),target),target,args.starts,spacing=.60))
        for index,(_,pose) in enumerate(seed_bank):
            bands = split_bands(pose[:-1],(2,3,5)[index%3])
            if bands:
                jobs.append((n,index,target,before,pose,bands,(-1.,1.)[index%2]))
    gradient_control(args.library.resolve(),jobs[0][4])
    args.output.mkdir(parents=True,exist_ok=False)
    accepted = {n:Decimal(row['incumbent_side']) for n,row in specs.items()}
    winners = {}
    closest = {}
    pending_path = args.output/'trials.csv'
    with ProcessPoolExecutor(max_workers=args.workers) as pool, \
            pending_path.open('x',encoding='utf-8',newline='') as file:
        writer = csv.writer(file,lineterminator='\n')
        writer.writerow(('n','index','groups','direction','grouped_violation','released_violation','loss','side_estimate'))
        pending = [pool.submit(solve,args.library.resolve(),job) for job in jobs]
        for done,future in enumerate(as_completed(pending),1):
            row,safe,pose = future.result()
            n = row[0]
            writer.writerow(row)
            file.flush()
            if safe is not None:
                if n not in closest or row[-1]<closest[n][0]:
                    closest[n] = row[-1],safe
                if row[-1]<float(accepted[n])-1e-8:
                    coords = list(decimal_rows(safe))
                    checks = evaluate_transports(n,coords)
                    sides = [checks[k]['side'] for k in ('decimal','float64_round_trip')]
                    if all(sides) and max(map(Decimal,sides))<accepted[n]:
                        accepted[n] = max(map(Decimal,sides))
                        winners[n] = coords
                        save_candidates(args.output/'verified_improvements.csv',winners)
                        print(f'n={n}: v20 and round trip accept side {accepted[n]}',flush=True)
            if done%6 == 0 or done==len(jobs):
                print(f'Finished {done}/{len(jobs)} segmented-band starts',flush=True)
    verified = {}
    for n,(_,pose) in closest.items():
        coords = list(decimal_rows(pose))
        save_candidates(args.output/f'closest_{n}.csv',{n:coords})
        verified[n] = evaluate_transports(n,coords)
    result = {'starts':len(jobs),'checked_closest':verified,'best_side':{n:str(side) for n,side in accepted.items()}}
    (args.output/'result.json').write_text(json.dumps(result,indent=2)+'\n',encoding='utf-8')


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('output',type=Path)
    p.add_argument('--library',type=Path,default=Path('autoresearch/temp1/pressure.dll'))
    p.add_argument('--workers',type=int,default=3)
    p.add_argument('--starts',type=int,default=8)
    args = p.parse_args()
    if min(args.workers,args.starts)<1:
        p.error('Positive search budgets are required')
    run(args)
