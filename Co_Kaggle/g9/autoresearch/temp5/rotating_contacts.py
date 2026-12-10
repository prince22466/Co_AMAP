"""Change separating faces while jointly moving and rotating the squares."""

import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor, as_completed
import csv
from decimal import Decimal
import json
from pathlib import Path
from time import perf_counter
import warnings

import numpy as np
from scipy.optimize import Bounds, LinearConstraint, milp
from scipy.sparse import coo_matrix

from autoresearch.common.contact_lp import Contacts
from autoresearch.common.geometry import groups, save_candidates
from autoresearch.common.polish import CLEARANCE, decimal_rows, pair_geometry
from autoresearch.temp2.search_gpu import Pressure, recenter
from autoresearch.temp4.tighten_roundtrip import evaluate_transports
from autoresearch.temp5.refit import assess, float_side, load_bank, refine
from autoresearch.temp5.setup import ROOT, targets


def contact_faces(pose, position, angle):
    i,j,dx,dy,x,y,dot,relative,support = pair_geometry(pose,np.sqrt(2)+2*position+1e-7)
    sign = np.where(dot>=0,1.,-1.)
    x,y = x*sign,y*sign
    projected = abs(dot)
    gap = projected-support[:,None]
    primary = gap.argmax(axis=1)
    row = np.arange(len(i))
    rotation = -dx[:,None]*y+dy[:,None]*x
    reach = 2*position*(abs(x)+abs(y))+angle*(2+abs(rotation))
    keep = gap[row,primary] < reach[row,primary]+CLEARANCE
    i,j,x,y,projected,relative,gap,primary,reach,rotation = (
        value[keep] for value in (i,j,x,y,projected,relative,gap,primary,reach,rotation))
    row = np.arange(len(i))
    cross = x*y[row,primary,None]-y*x[row,primary,None]
    alternate = np.where(abs(cross)>.004,gap,-np.inf).argmax(axis=1)
    return i,j,x,y,projected,relative,gap,primary,alternate,reach,rotation


class RotatingStep:
    def __init__(self,pose,box,position,angle,window,limit,dip):
        self.n = n = len(pose)
        self.dip = dip
        i,j,x,y,projected,relative,gap,primary,other,reach,rotation = contact_faces(pose,position,angle)
        self.i,self.j,self.axes = i,j,np.stack((x,y),axis=2)
        self.primary,self.other = primary,other
        row = np.arange(len(i))
        supported = gap[row,other]+reach[row,other] >= -0.003
        supported &= gap[row,primary] <= reach[row,primary]-dip
        candidates = np.flatnonzero(supported)
        if window is not None:
            midpoint = (pose[i[candidates],:2]+pose[j[candidates],:2])/2
            candidates = candidates[np.linalg.norm(midpoint-window,axis=1)<4.0]
        strength = .1+np.abs(np.sin(2*relative[candidates]))
        if window is None:
            contact_model = Contacts(pose,position)
            fixed = contact_model.lp(.8)
            if fixed.success:
                loads = dict(zip(zip(contact_model.i,contact_model.j),
                                 abs(fixed.ineqlin.marginals[:len(contact_model.i)])))
                strength += [3*loads.get((i[k],j[k]),0.) for k in candidates]
        penalty = .02+abs(gap[candidates,primary[candidates]])-np.minimum(0.,gap[candidates,other[candidates]])
        eligible = candidates[np.argsort(-strength/penalty,kind='stable')[:limit]]
        self.eligible = eligible
        bits = 6*n+1+np.arange(len(eligible))
        count = 6*n+1+len(bits)
        motion = np.r_[np.full(2*n,position),np.full(n,angle)]
        self.lower = np.r_[-motion,0.,np.zeros(3*n+len(bits))]
        self.upper = np.r_[motion,.15,motion,np.ones(len(bits))]
        self.cost = np.zeros(count)
        self.cost[3*n] = 1.
        self.cost[3*n+1:6*n+1] = 2e-6
        self.cost[bits] = 1e-7
        self.integrality = np.zeros(count,dtype=int)
        self.integrality[bits] = 1
        primary_bit = np.full(len(i),-1,dtype=int)
        primary_bit[eligible] = bits
        values,columns,indexes,bounds = [],[],[],[]
        end = 0

        def append(rhs,cols,coeff):
            nonlocal end
            rhs = np.atleast_1d(rhs)
            ids = np.arange(end,end+len(rhs))
            end += len(rhs)
            bounds.append(rhs)
            for col,mult in zip(cols,coeff,strict=True):
                indexes.append(ids)
                columns.append(np.broadcast_to(col,rhs.shape))
                values.append(np.broadcast_to(mult,rhs.shape))

        cosine,sine = np.cos(relative),np.sin(relative)

        def pair_rows(pairs, faces, mode):
            for cs in (-1,1):
                for ss in (-1,1):
                    # Keep every support branch that can become active within the angle bounds.
                    hits = (cs*cosine[pairs]>=-2*angle)&(ss*sine[pairs]>=-2*angle)
                    k,kx = pairs[hits],faces[hits]
                    support = (1+cs*cosine[k]+ss*sine[k])/2
                    deriv = (-cs*sine[k]+ss*cosine[k])/2
                    xi,yi = x[k,kx],y[k,kx]
                    g_i = -((kx<2)*rotation[k,kx])-deriv
                    g_j = -((kx>=2)*rotation[k,kx])+deriv
                    rhs = projected[k,kx]-support-CLEARANCE
                    cols = (i[k],j[k],n+i[k],n+j[k],2*n+i[k],2*n+j[k],3*n)
                    coeff = (xi,-xi,yi,-yi,g_i,g_j,-1.)
                    big = np.maximum(0.,2*position*(abs(xi)+abs(yi))+angle*(abs(g_i)+abs(g_j))-rhs)
                    bit = np.maximum(primary_bit[k],0)
                    if mode=='alternate':
                        rhs = rhs+big
                        coeff = (*coeff,big)
                    else:
                        coeff = (*coeff,np.where(primary_bit[k]>=0,-big,0.))
                    append(rhs,(*cols,bit),coeff)

        pair_rows(row,primary,'primary')
        pair_rows(eligible,other[eligible],'alternate')
        if dip and len(eligible):
            k,kx = eligible,primary[eligible]
            cs,ss = np.where(cosine[k]>=0,1.,-1.),np.where(sine[k]>=0,1.,-1.)
            d = (-cs*sine[k]+ss*cosine[k])/2
            rhs = -(gap[k,kx]-CLEARANCE)-dip
            xi,yi = x[k,kx],y[k,kx]
            g_i,g_j = (kx<2)*rotation[k,kx]+d,(kx>=2)*rotation[k,kx]-d
            big = np.maximum(0.,2*position*(abs(xi)+abs(yi))+angle*(abs(g_i)+abs(g_j))-rhs)
            append(rhs+big,(i[k],j[k],n+i[k],n+j[k],2*n+i[k],2*n+j[k],bits),
                   (-xi,xi,-yi,yi,g_i,g_j,big))
            append([-1.],tuple(bits),tuple(-1. for _ in bits))

        coords = np.arange(n)
        c,s = np.cos(pose[:,2]),np.sin(pose[:,2])
        for side in (-1,1):
            half,derivative = (c+side*s)/2,(-s+side*c)/2
            for axis in (0,1):
                xy = coords+axis*n
                append(pose[:,axis]-half,(xy,2*n+coords,3*n),(-1.,derivative,-1.))
                append(box-pose[:,axis]-half,(xy,2*n+coords,3*n),(1.,derivative,-1.))
        indexes_motion = np.arange(3*n)
        for sign in (-1,1):
            append(np.zeros(3*n),(indexes_motion,indexes_motion+3*n+1),(sign,-1.))
        self.matrix = coo_matrix((np.concatenate(values),(np.concatenate(indexes),np.concatenate(columns))),
                                 shape=(end,count)).tocsc()
        self.matrix.eliminate_zeros()
        self.rhs = np.concatenate(bounds)

    def solve(self,seconds,pins=None):
        lo,hi = self.lower.copy(),self.upper.copy()
        if pins is not None:
            lo[self.integrality!=0] = pins
            hi[self.integrality!=0] = pins
        with warnings.catch_warnings():
            warnings.filterwarnings('ignore',category=RuntimeWarning,message='Unrecognized options.*')
            return milp(self.cost,integrality=self.integrality,
                        bounds=Bounds(lo,hi),constraints=LinearConstraint(self.matrix,-np.inf,self.rhs),
                        options={'time_limit':seconds,'threads':1,'mip_abs_gap':5e-8,
                                 'mip_feasibility_tolerance':1e-8})


def trial(job):
    n,label,index,pose,box,window,position,angle,limit,dip,seconds,library = job
    start = perf_counter()
    native = Pressure(library)
    pose = recenter(pose,box)
    system = RotatingStep(pose,box,position,angle,window,limit,dip)
    guess = system.solve(seconds)
    output = None
    slack = picks = before = after = side = None
    if guess.x is not None:
        slack = float(guess.x[3*n])
        picks = int(np.count_nonzero(guess.x[system.integrality!=0]>.5))
        proposed = pose+guess.x[:3*n].reshape(3,n).T
        proposed,(before,_) = assess(native,proposed,box)
        output = native.repair(proposed,box,510)
        output,(after,_) = assess(native,output,box)
        side,_ = float_side(output)
    row = (n,label,index,position,angle,dip,len(system.eligible),guess.status,slack,picks,before,after,side,
           perf_counter()-start)
    return row,output


def run(args):
    specs = {int(row['n']):row for row in targets()}
    chosen = set(args.sizes or specs)
    if chosen-specs.keys():
        raise ValueError('Select sizes from the Temp 5 targets')
    base = dict(groups(ROOT/'incumbent.csv'))
    jobs = []
    for n in sorted(chosen):
        target = float(specs[n]['published_side'])
        start = np.asarray(base[n],dtype=float)
        seeds = [('incumbent',start)]
        seeds.extend([(label,pose) for label,pose in load_bank(n,ROOT/'bank') if len(pose)==n][:args.donors])
        for label,pose in seeds:
            logical = recenter(pose,target)
            tilted = np.flatnonzero(abs(logical[:,2])>.085)
            rng = np.random.default_rng(n+727*len(jobs))
            centers = logical[rng.choice(tilted,2,replace=False),:2] if len(tilted)>=2 else []
            for window in (None,*centers):
                for position,angle,dip in ((.079,.035,0.),(.122,.070,.012),(.20,.105,.032)):
                    jobs.append((n,label,len(jobs),pose,target,window,position,angle,args.switches,dip,
                                 args.seconds,args.library.resolve()))
    args.output.mkdir(parents=True,exist_ok=False)
    best = {n:Decimal(specs[n]['incumbent_side']) for n in chosen}
    winners = {}
    screened = {n:[] for n in chosen}
    verified = []
    statuses = Counter()
    with ProcessPoolExecutor(max_workers=args.workers) as pool, \
            (args.output/'trials.csv').open('x',encoding='utf-8',newline='') as file:
        writer = csv.writer(file,lineterminator='\n')
        writer.writerow(('n','source','index','position_trust','angle_trust','required_face_overlap','eligible_faces',
                         'status','affine_slack','selected_alternatives','before_repair','after_repair','side','seconds'))
        pending = [pool.submit(trial,job) for job in jobs]
        for done,future in enumerate(as_completed(pending),1):
            row,pose = future.result()
            writer.writerow(row)
            file.flush()
            statuses[row[7]] += 1
            if pose is not None:
                screened[row[0]].append((row,pose))
            if done%12==0 or done==len(jobs):
                print(f'Finished {done}/{len(jobs)} rotating contact models',flush=True)
        pending = []
        for n,seeds in screened.items():
            target = float(specs[n]['published_side'])
            for row,pose in sorted(seeds,key=lambda entry:(entry[0][12],entry[0][11]))[:args.finalists]:
                pending.append(pool.submit(refine,args.library.resolve(),row[:3],pose,target,float(best[n])))
        for future in as_completed(pending):
            row,safe,_ = future.result()
            if safe is None:
                continue
            n,label,index = row[:3]
            coords = list(decimal_rows(safe))
            checks = evaluate_transports(n,coords)
            verified.append({'n':n,'index':index,'source':label,'checks':checks})
            values = [checks[k]['side'] for k in ('decimal','float64_round_trip')]
            if all(values):
                value = max(map(Decimal,values))
                save_candidates(args.output/f'closest_{n}_{index}.csv',{n:coords})
                if value < best[n]:
                    best[n] = value
                    winners[n] = coords
                    save_candidates(args.output/'verified_improvements.csv',winners)
                    print(f'n={n}: v20 and round trip accept side {value}',flush=True)
    result = {'models':len(jobs),'statuses':dict(statuses),'refits':len(pending),'verified':verified,
              'best_side':{n:str(side) for n,side in best.items()}}
    (args.output/'result.json').write_text(json.dumps(result,indent=2)+'\n',encoding='utf-8')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output',type=Path)
    parser.add_argument('--library',type=Path,default=Path('autoresearch/temp1/pressure.dll'))
    parser.add_argument('--sizes',nargs='+',type=int)
    parser.add_argument('--workers',type=int,default=4)
    parser.add_argument('--donors',type=int,default=1)
    parser.add_argument('--switches',type=int,default=26)
    parser.add_argument('--seconds',type=float,default=3.0)
    parser.add_argument('--finalists',type=int,default=4)
    args = parser.parse_args()
    if min(args.workers,args.switches,args.seconds,args.finalists)<=0 or args.donors<0:
        parser.error('Positive search budgets are required')
    run(args)
