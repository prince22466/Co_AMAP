"""Generate independent small-size multi-angle lattice candidates and select a packing."""
import argparse
import hashlib
import itertools
import json
import math
from pathlib import Path

import numpy as np
from scipy.optimize import Bounds, LinearConstraint, milp
from scipy.sparse import coo_matrix
from scipy.spatial import cKDTree

from autoresearch.common.geometry import bounds, grid_side, groups, save_candidates, side
from .frontier_budget import lift
from .vacancy_relax import check

MARGIN=2e-8

def lattice(L,a,origin):
    c,s=math.cos(a),math.sin(a)
    w=(abs(c)+abs(s))/2+MARGIN
    m=math.ceil(1.5*L)
    pitch=1+3*MARGIN
    for i,j in itertools.product(range(-m,m+1),repeat=2):
        x=origin[0]+pitch*(i*c-j*s)
        y=origin[1]+pitch*(i*s+j*c)
        if w<=x<=L-w and w<=y<=L-w:
            yield x,y,a

def pool(L,mode):
    o=(L/2,L/2)
    a=.5+MARGIN
    # Anchor square centers at either wall or a centered axis lattice.
    ps=set()
    for origin in itertools.product((a,L-a,L/2),repeat=2):
        ps.update(lattice(L,0.,origin))
    corners=list(itertools.product((0,1),repeat=2))
    if mode=='corners':
        # Clockwise pinwheel pitches, anchored in the four corners.
        for theta in (12,24,36,45):
            for ix,iy in corners:
                angle=math.radians(theta)*(1 if ix==iy else -1)
                w=(abs(math.cos(angle))+abs(math.sin(angle)))/2+1.01*MARGIN
                ps.update(lattice(L,angle,(L-w if ix else w,L-w if iy else w)))
        ps.update(lattice(L,math.pi/4,o))
    elif mode=='center':
        # Uniform rotated lattices with independent half-period phases.
        for theta in (8,16,24,32,40,45):
            for sign in (-1,1):
                angle=math.radians(theta)*sign
                u=np.array([math.cos(angle),math.sin(angle)])
                for signp in (-1,0,1):
                    ps.update(lattice(L,angle,tuple(np.array(o)+signp*.36*u)))
    else:
        raise ValueError(mode)
    # Equivalent numerical copies inflate the graph without adding geometry.
    table={}
    for p in sorted(ps):
        key=round(p[0],9),round(p[1],9),round(math.remainder(p[2],math.pi/2),9)
        table.setdefault(key,p)
    return np.asarray(list(table.values()))

def edges(ps):
    xy,a=ps[:,:2],ps[:,2]
    i,j=cKDTree(xy).query_pairs(1.42,output_type='ndarray').T
    d=xy[j]-xy[i]
    u=np.column_stack((np.cos(a),np.sin(a)))
    v=np.column_stack((-u[:,1],u[:,0]))
    axes=np.stack((u[i],v[i],u[j],v[j]),axis=1)
    span=.5*(1+abs(np.cos(a[j]-a[i]))+abs(np.sin(a[j]-a[i])))
    separation=np.max(abs(np.einsum('nk,nak->na',d,axes)),axis=1)
    bad=separation<span+MARGIN
    return np.column_stack((i[bad],j[bad]))

def greedy_incumbent(ps,bad,L):
    """Use a certified-in-the-model grid floor, then test randomized graph fills."""
    n=len(ps)
    by_pose={tuple(round(float(v),9) for v in p):i for i,p in enumerate(ps)}
    origins=(.5+MARGIN,.5+MARGIN)
    grid=[by_pose[tuple(round(v,9) for v in p)] for p in lattice(L,0.,origins)]
    masks=[0]*n
    for i,j in bad:
        ii,jj=int(i),int(j)
        masks[ii]|=1<<jj
        masks[jj]|=1<<ii
    gmask=sum(1<<int(i) for i in grid)
    if any(masks[i]&gmask for i in grid):
        raise AssertionError("Wall-aligned control is not independent")
    best=grid
    rng=np.random.default_rng(20261211)
    degree=np.array([b.bit_count() for b in masks],dtype=float)
    for noise in (0.,6.,20.,70.):
        for _ in range(1 if noise==0 else 100):
            order=np.argsort(degree+noise*rng.gumbel(size=n),kind='stable')
            chosen=[]
            quarantine=0
            for i0 in order:
                i=int(i0)
                if (quarantine>>i)&1:
                    continue
                chosen.append(i)
                quarantine|=masks[i]
            if len(chosen)>len(best):
                best=chosen
    return ps[best]

def solve(ps,L,seconds):
    bad=edges(ps)
    n=len(ps)
    # All centers in a bin of diagonal less than 1 form a clique.
    cliques={}
    for i,p in enumerate(ps):
        cliques.setdefault(tuple(np.floor(p[:2]/.7).astype(int)),[]).append(i)
    cliques=[c for c in cliques.values() if len(c)>1]
    ri=np.r_[np.repeat(np.arange(len(bad)),2),
             np.concatenate([np.repeat(len(bad)+i,len(c)) for i,c in enumerate(cliques)])
             if cliques else np.empty(0,dtype=int)]
    ci=np.r_[bad.ravel(),np.concatenate(cliques) if cliques else np.empty(0,dtype=int)]
    A=coo_matrix((np.ones(len(ri)),(ri,ci)),shape=(len(bad)+len(cliques),n)).tocsc()
    greedy=greedy_incumbent(ps,bad,L)
    out=milp(-np.ones(n),integrality=np.ones(n),bounds=Bounds(0,1),
             constraints=LinearConstraint(A,-np.inf,1),
             options=dict(time_limit=seconds,mip_rel_gap=0.0))
    proposed=ps[out.x>.5] if out.x is not None else None
    candidate=proposed if proposed is not None and len(proposed)>len(greedy) else greedy
    ub=getattr(out,'mip_dual_bound',None)
    return candidate,dict(pool=n,edges=len(bad),cliques=len(cliques),status=int(out.status),
                          incumbent=len(candidate), greedy_incumbent=len(greedy),
                          solver_incumbent=len(proposed) if proposed is not None else None,
                          pool_upper_bound=-float(ub) if ub is not None and np.isfinite(ub) else None)

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('baseline',type=Path)
    parser.add_argument('out',type=Path)
    parser.add_argument('--seconds',type=int,default=10)
    parser.add_argument('--scale',type=float,default=.02,help='Shortening relative to grid side')
    args=parser.parse_args()
    args.out.mkdir(parents=True,exist_ok=True)
    base={n:grid_side(n) for n in range(1,1001)}
    for n,r in groups(args.baseline):
        base[n]=min(base[n],side(bounds([tuple(map(float,x)) for x in r])))
    p,stats=solve(pool(2.715,'corners'),2.715,args.seconds)
    rows,verified=check(p) if p is not None else (None,None)
    if rows is None or len(rows)<5 or verified>2.715:
        raise RuntimeError(f'Positive control failed: {stats}, {verified}')
    ctl=dict(stats,verified_side=verified)
    print(ctl,flush=True)
    results,offers=[],{}
    for n,k in [(58,8),(75,9),(94,10)]:
        L=k-args.scale
        for mode in ('corners','center'):
            p,stats=solve(pool(L,mode),L,args.seconds)
            rec=dict(stats,n=n,target_side=L,mode=mode)
            if p is not None:
                rows,verified=check(p)
                rec['v20_verified_count']=len(rows) if rows is not None else None
                rec['v20_verified_side']=verified
                if rows is not None and len(rows)>=n and verified<base[n]-1e-7:
                    take=rows[:n]
                    if n not in offers or verified<offers[n][0]:
                        offers[n]=verified,take
            results.append(rec)
            print(rec,flush=True)
    save_candidates(args.out/'offers.csv',{n:v[1] for n,v in offers.items()})
    report=dict(control=ctl,runs=results,baseline_sha256=hashlib.sha256(args.baseline.read_bytes()).hexdigest(),
                verified_offers={n:v[0] for n,v in offers.items()},
                target_gain_if_constructed={n:sum(lift(base,n,k-args.scale).values())
                                            for n,k in [(58,8),(75,9),(94,10)]})
    (args.out/'receipt.json').write_text(json.dumps(report,indent=2)+'\n')

if __name__=='__main__':
    main()
