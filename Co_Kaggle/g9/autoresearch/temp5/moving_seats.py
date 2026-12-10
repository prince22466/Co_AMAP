"""Select movable square placements inside a window of a one-short packing."""

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from decimal import Decimal
import json
from pathlib import Path

from highspy import Highs, SolutionStatus
import numpy as np
from scipy.sparse import coo_matrix
from scipy.spatial import cKDTree

from autoresearch.common.geometry import groups, save_candidates
from autoresearch.common.polish import add_clearance, half_extent, pair_geometry
from autoresearch.temp2.contact_sites import centers_at_contacts
from autoresearch.temp2.search_gpu import recenter
from autoresearch.temp5.graft_augment_seeds import ALTERNATES
from autoresearch.temp5.grow_insertions import cavities
from autoresearch.temp5.refit import refine
from autoresearch.temp5.setup import ROOT, targets
from autoresearch.temp5.weld_check import verify
from autoresearch.temp5.weld_completion import orient, weld


GAP = 3e-9


def violation(pose, box):
    *_, dot, _, support = pair_geometry(pose, np.sqrt(2) + GAP)
    pair = np.max(support - np.max(abs(dot), axis=1), initial=0.)
    extent = half_extent(pose[:, 2, None])
    return float(max(pair, np.max(extent-pose[:, :2]), np.max(extent+pose[:, :2]-box)))


class SeatModel:
    def __init__(self, fixed, seats, need, box, movement, cap, cuts=True):
        self.fixed, self.seats, self.need = fixed, seats, need
        self.count = len(seats)
        self.slack = 3*self.count
        self.pick = np.arange(self.count)+2*self.count
        extent = half_extent(seats[:, 2, None])
        low = np.maximum(-movement, extent-seats[:, :2])
        high = np.minimum(movement, box-extent-seats[:, :2])
        if np.any(low > high):
            raise ValueError('Seat outside its movable window')
        self.lower = np.r_[low.ravel(), np.zeros(self.count+1)].tolist()
        self.upper = np.r_[high.ravel(), np.ones(self.count), cap].tolist()
        self.integer = [0]*(2*self.count) + [1]*self.count + [0]
        self.rows, self.cols, self.data, self.rhs = [], [], [], []
        self.axis_choices = 0
        self.cuts = cuts
        self.conflicts = {int(bit):set() for bit in self.pick}
        self.add(self.pick, -np.ones(self.count), -need)

        pose = np.vstack((seats, fixed))
        i, j, _, _, ax, ay, dot, _, support = pair_geometry(pose, np.sqrt(2)+2*movement+GAP)
        active = i < self.count
        for a,b,x,y,projection,gap in zip(i[active],j[active],ax[active],ay[active],
                                          dot[active],support[active]+GAP,strict=True):
            gates = [self.pick[a]]
            slots = [2*a,2*a+1]
            coeff = np.column_stack((x,y))
            if b < self.count:
                gates.append(self.pick[b])
                slots.extend((2*b,2*b+1))
                coeff = np.column_stack((coeff,-coeff))
            self.pair(slots,coeff,projection-gap,projection+gap,gates,cap)
        self.cliques = self.add_cliques() if self.cuts else 0

    def add(self, cols, coeff, upper):
        self.rows.extend([len(self.rhs)]*len(cols))
        self.cols.extend(cols)
        self.data.extend(coeff)
        self.rhs.append(upper)

    def add_cliques(self):
        rank = sorted(self.conflicts,key=lambda bit:(-len(self.conflicts[bit]),bit))
        visited = set()
        for start in rank:
            clique = [start]
            remaining = self.conflicts[start].copy()
            while remaining:
                next_bit = min(remaining,key=lambda bit:(-len(remaining & self.conflicts[bit]),bit))
                clique.append(next_bit)
                remaining &= self.conflicts[next_bit]
            signature = tuple(sorted(clique))
            if len(clique)>2 and signature not in visited:
                visited.add(signature)
                self.add(clique,np.ones(len(clique)),1.)
        return len(visited)

    def pair(self, slots, axes, positive, negative, gates, cap):
        lower = np.asarray([self.lower[i] for i in slots])
        upper = np.asarray([self.upper[i] for i in slots])
        axes = np.vstack((axes,-axes))
        bound = np.r_[positive,-negative]
        minima = np.sum(axes*np.where(axes>=0,lower,upper),axis=1)
        maxima = np.sum(axes*np.where(axes>=0,upper,lower),axis=1)
        if np.any(maxima <= bound):
            return
        # Square symmetry can give the same axis twice.
        unique = np.unique(np.round(np.column_stack((axes,bound)),11),axis=0,return_index=True)[1]
        options = [k for k in unique if minima[k] <= bound[k]+cap+1e-10]
        if not options:
            self.add(gates,np.ones(len(gates)),len(gates)-1)
            if len(gates)==2:
                a,b = gates
                self.conflicts[a].add(b)
                self.conflicts[b].add(a)
            return
        if len(options) == 1:
            choices = [gates]
        else:
            bits = list(range(len(self.lower),len(self.lower)+len(options)))
            self.lower.extend([0.]*len(bits))
            self.upper.extend([1.]*len(bits))
            self.integer.extend([1]*len(bits))
            self.axis_choices += 1
            self.add([*gates,*bits],np.r_[np.ones(len(gates)),-np.ones(len(bits))],len(gates)-1)
            if self.cuts:
                for gate in gates:
                    self.add([*bits,gate],np.r_[np.ones(len(bits)),-1.],0.)
            choices = [[bit] for bit in bits]
        for k,selected in zip(options,choices,strict=True):
            offset = max(0.,maxima[k]-bound[k])+1e-10
            self.add([*slots,self.slack,*selected],np.r_[axes[k],-1.,[offset]*len(selected)],
                     bound[k]+offset*len(selected))

    def solve(self, seconds, warm):
        width = len(self.lower)
        matrix = coo_matrix((self.data,(self.rows,self.cols)),shape=(len(self.rhs),width)).tocsr()
        solver = Highs()
        for name,value in dict(threads=1,output_flag=False,time_limit=seconds,mip_rel_gap=0.,
                               mip_abs_gap=1e-8,mip_feasibility_tolerance=1e-8).items():
            solver.setOptionValue(name,value)
        columns = np.arange(width,dtype=np.int32)
        cost = np.zeros(width)
        cost[self.slack] = 1.
        solver.addVars(width,self.lower,self.upper)
        solver.changeColsCost(width,columns,cost)
        solver.changeColsIntegrality(width,columns,np.asarray(self.integer,dtype=np.uint8))
        solver.addRows(len(self.rhs),np.full(len(self.rhs),-np.inf),self.rhs,matrix.nnz,
                       matrix.indptr,matrix.indices,matrix.data)
        if warm is not None:
            keep,depth = warm
            known = np.r_[np.zeros(2*self.count),keep,depth]
            solver.setSolution(len(known),columns[:len(known)],known)
        solver.run()
        details, result = solver.getInfo(), solver.getSolution()
        status = solver.modelStatusToString(solver.getModelStatus())
        bound = details.mip_dual_bound
        position = None
        if result.value_valid and details.primal_solution_status==SolutionStatus.kSolutionStatusFeasible:
            values = np.asarray(result.col_value)
            chosen = values[self.pick]>.5
            moved = self.seats[chosen].copy()
            moved[:, :2] += values[:2*self.count].reshape(-1,2)[chosen]
            position = np.vstack((self.fixed,moved[:self.need]))
        return status,int(details.mip_node_count),float(bound) if np.isfinite(bound) else None,position


def candidate_depth(probes, host):
    close = cKDTree(probes[:, :2]).sparse_distance_matrix(cKDTree(host[:, :2]),1.415,
                                                         output_type='ndarray')
    i,j = close['i'],close['j']
    delta = probes[i,:2]-host[j,:2]
    angles = np.column_stack((probes[i,2],host[j,2]))
    x,y = delta.T
    c,s = np.cos(angles),np.sin(angles)
    peak = np.maximum(abs(x[:,None]*c+y[:,None]*s),abs(y[:,None]*c-x[:,None]*s)).max(axis=1)
    depths = np.maximum(0.,.5+half_extent(angles[:,0]-angles[:,1])-peak)
    worst = np.zeros(len(probes))
    np.maximum.at(worst,i,depths)
    squared = np.bincount(i,weights=depths**2,minlength=len(probes))
    return worst,squared


def extra_seats(local, fixed, alternate, origins, point, box, radius, limit):
    center = point[:2]
    sample = np.unique(np.round(local[:,2],3))
    sample = sample[np.argsort(-abs(sample))[:4]]
    angles = np.unique(np.r_[point[2],sample,np.deg2rad([-39,-26,-13,0,13,26,39])])
    contacts = list(centers_at_contacts(np.vstack((local,fixed)),center,min(radius,2.4),box,angles))
    pool = np.vstack((origins,alternate,point,local+[0.,0.,.09],local-[0.,0.,.09],*contacts))
    pool[:,2] = (pool[:,2]+np.pi/4)%(np.pi/2)-np.pi/4
    extent = half_extent(pool[:,2,None])
    inside = ((pool[:,:2]>=extent)&(pool[:,:2]<=box-extent)).all(axis=1)
    pool = pool[inside & (np.linalg.norm(pool[:,:2]-center,axis=1)<radius+.25)]
    worst,squared = candidate_depth(pool,np.vstack((local,fixed)))
    external,_ = candidate_depth(pool,fixed)
    rank = np.argsort(worst+.45*squared+1.6*external,kind='stable')
    chosen = []
    bins = set()
    for k in rank:
        candidate = pool[k]
        token = tuple(np.rint(candidate/[.29,.29,.26]).astype(int))
        if token in bins or np.any(np.max(abs(local-candidate),axis=1)<.021):
            continue
        chosen.append(candidate)
        bins.add(token)
        if len(chosen)==limit:
            break
    return np.asarray(chosen).reshape(-1,3)


def run_trial(job):
    n,index,box,host,alternate,origins,point,radius,movement,cap,extra,seconds,cuts = job
    active = np.linalg.norm(host[:,:2]-point[:2],axis=1)<radius
    local, fixed = host[active],host[~active]
    supplement = extra_seats(local,fixed,alternate,origins,point,box,radius,extra)
    need = len(local)+1
    poses = np.vstack((local,supplement))
    model = SeatModel(fixed,poses,need,box,movement,cap,cuts)
    warm = None
    if len(supplement):
        depth,_ = candidate_depth(supplement,host)
        best = int(np.argmin(depth))
        if depth[best]+GAP < cap:
            mask = np.arange(len(poses)) < len(local)
            mask[len(local)+best] = True
            warm = (mask,float(depth[best]+GAP))
    status,nodes,bound,pose = model.solve(seconds,warm)
    worst = violation(pose,box) if pose is not None else None
    row = dict(n=n,index=index,box=box,radius=radius,movement=movement,overlap_cap=cap,
               local=len(local),options=len(poses),variables=len(model.lower),rows=len(model.rhs),
               disjunctions=model.axis_choices,cliques=model.cliques,warm=warm is not None,
               status=status,nodes=nodes,
               bound=bound,violation=worst,x=float(point[0]),y=float(point[1]))
    return row,pose


def controls():
    empty = np.empty((0,3))
    # Three distinct 1D anchors are only feasible when one can move.
    seats = np.array([[.5,.5,0.],[1.44,.5,0.],[2.5,.5,0.],[.5,.51,0.]])
    for movement,expected in ((0.,.06),(.08,0.)):
        model = SeatModel(empty,seats,3,3.,movement,.23)
        status,_,_,pose = model.solve(3.,None)
        assert status=='Optimal' and len(pose)==3
        np.testing.assert_allclose(violation(pose,3.),expected,atol=2e-8)
    assert SeatModel(seats[:1],seats[3:],1,3.,.05,.05).solve(3.,None)[0]=='Infeasible'
    duplicates = np.array([[.50,.50,0.],[.50,.51,0.],[.51,.50,.02]])
    model = SeatModel(empty,duplicates,2,3.,.05,.05)
    assert model.cliques==1 and model.solve(3.,None)[0]=='Infeasible'


def run(args):
    controls()
    args.output.mkdir(parents=True,exist_ok=False)
    specs = {int(row['n']):row for row in targets()}
    predecessors = dict(groups(ROOT/'predecessors.csv'))
    weld_source = np.asarray(dict(groups(ROOT/'audit/verified_improvements.csv'))[491],dtype=float)
    jobs = []
    for n in args.sizes:
        target = float(specs[n]['published_side'])
        box = target+args.wider
        base = np.asarray(predecessors[n-1],dtype=float)
        donor = np.asarray(dict(groups(ALTERNATES[n]))[n-1],dtype=float) if n!=456 else base
        host = recenter(add_clearance(donor),box)
        alternate = recenter(base,box)
        if n==794:
            prepared = orient(weld_source,0)
            origins = recenter(np.vstack(weld(prepared,prepared,6.000000108,6.000000108,box)),box)
        else:
            origins = np.empty((0,3))
        for index,(_,point) in enumerate(cavities(host,box,args.centers,spacing=2.2)):
            for radius,movement in zip(args.radii,args.moves,strict=True):
                jobs.append((n,index,box,host,alternate,origins,point,radius,movement,args.cap,
                             args.options,args.seconds,not args.without_cuts))
    answers = []
    verified = []
    gains = {}
    with ProcessPoolExecutor(max_workers=args.workers) as pool, (args.output/'trials.jsonl').open('x') as log:
        pending = {pool.submit(run_trial,job):index for index,job in enumerate(jobs)}
        for future in as_completed(pending):
            row,pose = future.result()
            row['candidate'] = pending[future]
            log.write(json.dumps(row)+'\n')
            log.flush()
            if pose is not None:
                answers.append((row['candidate'],row,pose))
            print(f"n={row['n']} window={row['index']} radius={row['radius']} {row['status']} "
                  f"bound={row['bound']} violation={row['violation']}",flush=True)
        np.savez_compressed(args.output/'witnesses.npz',
                            **{f"n{row['n']}_{i}":pose for i,row,pose in answers})
        for n in args.sizes:
            finalists = sorted((item for item in answers if item[1]['n']==n),
                               key=lambda item:(item[1]['violation'],item[0]))[:args.finalists]
            target,incumbent = (float(specs[n][key]) for key in ('published_side','incumbent_side'))
            for i,row,pose in finalists:
                result,safe,_ = refine(args.library,(n,'moving_seats',i),pose,target,incumbent)
                recorded = [None if isinstance(value,float) and not np.isfinite(value) else value
                            for value in result]
                item = dict(candidate=i,n=n,trial=row,refit=recorded,checks={})
                attempts = [pose] if row['violation']<2e-8 else []
                if safe is not None:
                    attempts.append(safe)
                for candidate in attempts:
                    _,_,_,rows,checks,side = verify((n,str(i),candidate))
                    item['checks'][str(len(item['checks']))] = checks
                    if side is None:
                        continue
                    save_candidates(args.output/f'checked_{n}_{i}_{len(item["checks"])}.csv',{n:rows})
                    if side < Decimal(specs[n]['incumbent_side']) and (n not in gains or side<gains[n][0]):
                        gains[n] = (side,rows)
                verified.append(item)
                print(f'n={n} refit {i}: target violation {result[3]:.9g}, candidate side {result[5]:.12f}',
                      flush=True)
    if gains:
        save_candidates(args.output/'verified_improvements.csv',{n:value[1] for n,value in gains.items()})
    (args.output/'result.json').write_text(json.dumps(verified,indent=2)+'\n',encoding='utf-8')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output',type=Path,nargs='?')
    parser.add_argument('--check',action='store_true')
    parser.add_argument('--sizes',type=int,nargs='+',choices=(456,738,794),default=(456,738,794))
    parser.add_argument('--centers',type=int,default=5)
    parser.add_argument('--radii',type=float,nargs='+',default=(2.65,3.55))
    parser.add_argument('--moves',type=float,nargs='+',default=(.065,.16))
    parser.add_argument('--cap',type=float,default=.18)
    parser.add_argument('--options',type=int,default=38)
    parser.add_argument('--seconds',type=float,default=12.)
    parser.add_argument('--workers',type=int,default=4)
    parser.add_argument('--wider',type=float,default=0.)
    parser.add_argument('--finalists',type=int,default=2)
    parser.add_argument('--without-cuts',action='store_true')
    parser.add_argument('--library',type=Path,default=Path('autoresearch/temp1/pressure.dll'))
    args = parser.parse_args()
    if args.check:
        controls()
        print('Movable three-seat, fixed-center overlap, and exterior-blocking controls passed.')
    else:
        run(args)
