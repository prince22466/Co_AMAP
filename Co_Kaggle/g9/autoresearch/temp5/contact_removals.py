"""Find small sets of squares whose removal relieves fixed separating faces."""

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import csv
from decimal import Decimal
import json
from pathlib import Path
import warnings

import numpy as np
from scipy.optimize import Bounds, LinearConstraint, milp
from scipy.sparse import coo_matrix, hstack, vstack

from autoresearch.common.contact_lp import Contacts
from autoresearch.common.geometry import groups, save_candidates
from autoresearch.common.polish import decimal_rows
from autoresearch.temp2.search_gpu import Pressure
from autoresearch.temp4.tighten_roundtrip import evaluate_transports
from autoresearch.temp5.refit import assess, float_side, refine
from autoresearch.temp5.setup import ROOT, targets


def fixed_system(pose, dimensions, trust):
    contacts = Contacts(pose, trust)
    n = contacts.n
    pair_ids = np.arange(len(contacts.i))
    pairs = contacts.pair_constraints(pair_ids, contacts.axis)[:, :2*n]
    walls = contacts.walls[:, :2*n]
    room = np.r_[contacts.room, contacts.wall_room]
    room[-2*n:] += np.repeat(np.asarray(dimensions)-contacts.side, n)
    return contacts,vstack((pairs,walls),format='csc'),room


def removal_model(pose, dimensions, trust, seconds, forbidden=(), max_removed=None):
    contacts,geometry,room = fixed_system(pose,dimensions,trust)
    n = contacts.n
    pair_ids = np.arange(len(contacts.i))
    wall_ids = len(pair_ids)+np.arange(4*n)
    pair_max = contacts.motion
    gate = coo_matrix(
        (np.r_[-np.maximum(0.,pair_max-contacts.room),
               -np.maximum(0.,pair_max-contacts.room),
               -np.maximum(0.,trust-room[wall_ids])],
         (np.r_[pair_ids,pair_ids,wall_ids],
          np.r_[contacts.i,contacts.j,np.tile(np.arange(n),4)])),
        shape=(len(room),n),
    )
    lower = np.r_[np.full(2*n,-trust),np.zeros(3*n)]
    upper = np.r_[np.full(2*n,trust),np.ones(n),np.full(2*n,trust)]
    identity = coo_matrix((np.ones(2*n),(np.arange(2*n),np.arange(2*n)))).tocsc()
    empty = coo_matrix((2*n,n))
    matrix = vstack((
        hstack((geometry,gate,coo_matrix((len(room),2*n)))),
        hstack((identity,empty,-identity)),
        hstack((-identity,empty,-identity)),
    ),format='csc')
    room = np.r_[room,np.zeros(4*n)]
    # With a cap at the previous cardinality, exclude each previous set.
    for selected in forbidden:
        exclude = coo_matrix((np.ones(len(selected)),(np.zeros(len(selected)),2*n+selected)),
                             shape=(1,5*n))
        matrix = vstack((matrix,exclude),format='csc')
        room = np.r_[room,len(selected)-1]
    if max_removed is not None:
        limit = coo_matrix((np.ones(n),(np.zeros(n),2*n+np.arange(n))),shape=(1,5*n))
        matrix = vstack((matrix,limit),format='csc')
        room = np.r_[room,max_removed]
    cost = np.r_[np.zeros(2*n),np.ones(n),np.full(2*n,.01/(2*n*trust))]
    with warnings.catch_warnings():
        warnings.filterwarnings('ignore',category=RuntimeWarning,message='Unrecognized options.*')
        result = milp(cost,integrality=np.r_[np.zeros(2*n),np.ones(n),np.zeros(2*n)],
                      bounds=Bounds(lower,upper),constraints=LinearConstraint(matrix,-np.inf,room),
                      options=dict(time_limit=seconds,threads=1,mip_rel_gap=0.,
                                   mip_feasibility_tolerance=1e-8))
    if result.x is None:
        return result,None,None
    new = contacts.source.copy()
    new[:,:2] += result.x[:2*n].reshape(2,n).T
    return result,np.flatnonzero(result.x[2*n:3*n]>.5),new


def controls():
    line = np.array([[.5,.5,0.],[1.5,.5,0.],[2.5,.5,0.]])
    for axis,expected in (((2.94,1.1),1),((3.1,1.1),0)):
        result,removed,_ = removal_model(line,axis,.15,3.)
        assert result.success and len(removed)==expected
    result,_,_ = removal_model(line,(2.94,1.1),.15,3.,max_removed=0)
    assert result.status==2
    result,first,_ = removal_model(line,(2.94,1.1),.15,3.,max_removed=1)
    result,second,_ = removal_model(line,(2.94,1.1),.15,3.,[first],1)
    assert result.success and not np.array_equal(first,second)


def models(job):
    n,pose,target,incumbent,mode,trust,seconds,count = job
    width = target if 'x' in mode else incumbent+2e-6
    height = target if 'y' in mode else incumbent+2e-6
    output = []
    exclusions = []
    cap = None
    for attempt in range(count):
        solved,removed,placement = removal_model(pose,(width,height),trust,seconds,exclusions,cap)
        lower_bound = getattr(solved,'mip_dual_bound',None)
        record = dict(n=n,mode=mode,trust=trust,attempt=attempt,status=solved.status,
                      bound=lower_bound if lower_bound is not None and np.isfinite(lower_bound) else None,
                      nodes=getattr(solved,'mip_node_count',None),dimensions=[width,height],
                      removed=None if removed is None else removed.tolist())
        output.append((record,placement))
        if removed is None or not len(removed):
            break
        cap = len(removed)
        exclusions.append(removed)
    return output


def reseat(job):
    n,index,source,pose,initial,removed,target,library,randomized = job
    pressure = Pressure(library)
    rng = np.random.default_rng(108941+3653*index+7*n)
    state = pose.copy()
    if randomized:
        removed = np.random.default_rng(93271+181*index+11*n).choice(n,len(removed),replace=False)
    state[removed] = initial[removed]
    radius = np.min(np.linalg.norm(state[:,None,:2]-state[removed,:2],axis=2),axis=1)
    influence = np.maximum(0.,1-radius/1.6)
    state[:,:2] += rng.normal(0.,.024,(n,2))*influence[:,None]
    state[:,2] += rng.normal(0.,.089,n)*influence
    for margin,iterations in ((.013,175),(.003,230),(0.,470)):
        state = pressure.repair(state,target+margin,iterations)
    _,(violation,loss) = assess(pressure,state,target)
    side,_ = float_side(state)
    row = n,index,source,randomized,violation,loss,side
    return row,state


def run(args):
    controls()
    sizes = {int(row['n']):row for row in targets() if int(row['n']) in args.sizes}
    layouts = dict(groups(ROOT/'incumbent.csv'))
    poses = {n:np.asarray(layouts[n],dtype=float) for n in sizes}
    sides = {n:(float(row['published_side'])-4e-7,float(row['incumbent_side'])) for n,row in sizes.items()}
    best = {n:Decimal(row['incumbent_side']) for n,row in sizes.items()}
    args.output.mkdir(parents=True,exist_ok=False)
    library = args.library.resolve()
    outputs = []
    repairs = []
    histories = []
    partial_checks = []
    full_checks = []
    wins = {}
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        pending = [pool.submit(models,(n,poses[n],*sides[n],mode,trust,args.seconds,args.variants))
                   for n in sizes for mode in ('x','y','xy') for trust in (.15,.44)]
        for future in as_completed(pending):
            outputs.extend(future.result())
        outputs.sort(key=lambda result: tuple(result[0][key] for key in ('n','mode','trust','attempt')))
        (args.output/'models.json').write_text(json.dumps([r for r,_ in outputs],indent=2)+'\n',encoding='utf-8')
        print(f'Completed {len(outputs)} removal models',flush=True)
        for index,(record,pose) in enumerate(outputs):
            if pose is None or not record['removed']:
                continue
            n = record['n']
            removed = np.asarray(record['removed'])
            source = f"{record['mode']}_{record['trust']}_{record['attempt']}"
            if record['mode']=='xy':
                partial = np.delete(pose,removed,axis=0)
                estimate,safe = float_side(partial)
                if safe is not None and estimate<=sides[n][0]+2e-7:
                    rows = list(decimal_rows(safe))
                    checks = evaluate_transports(len(rows),rows)
                    partial_checks.append(dict(n=n,model=index,count=len(rows),checks=checks))
                    if all(check['side'] for check in checks.values()):
                        save_candidates(args.output/f'partial_{n}_{index}.csv',{len(rows):rows})
            repairs.extend(pool.submit(reseat,(n,index,source,pose,poses[n],removed,sides[n][0],library,control))
                           for control in (False,True))
        with (args.output/'reseating.csv').open('x',encoding='utf-8',newline='') as stream:
            writer = csv.writer(stream,lineterminator='\n')
            writer.writerow(('n','model','profile','shuffled','violation','loss','side_estimate'))
            for done,future in enumerate(as_completed(repairs),1):
                row,pose = future.result()
                writer.writerow(row)
                stream.flush()
                histories.append((row,pose))
                if done%12==0 or done==len(repairs):
                    print(f'Completed {done}/{len(repairs)} reseating trials',flush=True)
        refits = {}
        for n in sizes:
            for control in (False,True):
                candidates = sorted((item for item in histories if item[0][0]==n and item[0][3]==control),
                                    key=lambda item:(item[0][4],item[0][6],item[0][1]))
                for row,pose in candidates[:args.deep]:
                    refits[pool.submit(refine,library,(n,row[2],row[1]),pose,*sides[n])] = row
        for job in as_completed(refits):
            row = refits[job]
            n,index,source,control = row[:4]
            detail,pose,_ = job.result()
            checks = None
            if pose is not None:
                coordinates = list(decimal_rows(pose))
                checks = evaluate_transports(n,coordinates)
                values = [value['side'] for value in checks.values()]
                if all(values):
                    label = 'shuffled' if control else 'targeted'
                    save_candidates(args.output/f'closest_{n}_{index}_{label}.csv',{n:coordinates})
                    side = max(map(Decimal,values))
                    if side<best[n]:
                        best[n] = side
                        wins[n] = coordinates
                        save_candidates(args.output/'verified_improvements.csv',wins)
                        print(f'n={n}: verified {side}',flush=True)
            full_checks.append(dict(n=n,index=index,source=source,shuffled=control,checks=checks,
                                    violation=detail[3]))
    result = dict(models=len(outputs),reseating=len(repairs),refits=len(refits),partial_checks=partial_checks,
                  full_checks=full_checks,best={n:str(side) for n,side in best.items()})
    (args.output/'result.json').write_text(json.dumps(result,indent=2)+'\n',encoding='utf-8')


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output',type=Path)
    parser.add_argument('--sizes',nargs='+',choices=(456,738,794),default=[456,738,794],type=int)
    parser.add_argument('--workers',type=int,default=3)
    parser.add_argument('--variants',type=int,default=2)
    parser.add_argument('--seconds',type=float,default=9.)
    parser.add_argument('--deep',type=int,default=2)
    parser.add_argument('--library',type=Path,default=ROOT.parent/'temp1'/'pressure.dll')
    args = parser.parse_args()
    if min(args.workers,args.variants,args.seconds,args.deep)<=0:
        parser.error('Use positive search budgets')
    run(args)
