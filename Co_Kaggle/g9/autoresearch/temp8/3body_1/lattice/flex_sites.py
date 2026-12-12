"""Finite two-dimensional refill with no global row structure."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from itertools import product
import json
from multiprocessing import get_context
from pathlib import Path
import numpy as np
from scipy.optimize import Bounds,LinearConstraint,milp
from scipy.sparse import coo_matrix
from scipy.spatial import cKDTree
from closure import load,side
from pilot import center,margin
from refit import checks
from regional_fill import explore

CLEAR=6e-8
FIXED_CLEAR=2.5e-8

def trim(p,q,L):
    p=np.unique(np.round(p,12),axis=0)
    good=(p>=.5+FIXED_CLEAR).all(axis=1)&(p<=L-.5-FIXED_CLEAR).all(axis=1)
    p=p[good]
    pp=np.c_[p,np.zeros(len(p))]
    if not len(q):
        return pp
    d=cKDTree(p).sparse_distance_matrix(cKDTree(q[:,:2]),np.sqrt(2)+1e-6,output_type='coo_matrix')
    bad=margin(pp[d.row],q[d.col])<FIXED_CLEAR
    return np.delete(pp,np.unique(d.row[bad]),axis=0)

def clique_matrix(p,D):
    # Every Chebyshev conflict edge lies in some enumerated clique:
    # pick the smaller x as the left edge, then smaller y inside it.
    cliques=set()
    x,y=p[:,:2].T
    for X in np.unique(x):
        i=np.flatnonzero((x>=X)&(x<=X+D))
        row=i[np.argsort(y[i],kind='stable')]
        yy=y[row]
        end=np.searchsorted(yy,yy+D,side='right')
        tail=-1
        for j,k in enumerate(end):
            # For the same x slice, a window with unchanged right end
            # is a subset of the previous window.
            if k-j>1 and k!=tail:
                cliques.add(tuple(sorted(row[j:k])))
            tail=k
    cliques=sorted(cliques)
    ri=np.repeat(np.arange(len(cliques)),[len(t) for t in cliques])
    cj=[x for t in cliques for x in t]
    return coo_matrix((np.ones(len(cj)),(ri,cj)),shape=(len(cliques),len(p))).tocsc()

def optimize(p,secs=8.):
    A=clique_matrix(p,1.+CLEAR)
    res=milp(-np.ones(len(p)),integrality=np.ones(len(p)),bounds=Bounds(0,1),
             constraints=LinearConstraint(A,-np.inf,1),
             options=dict(time_limit=secs,mip_rel_gap=0.))
    if res.x is None:
        return res.status,None,None,A.shape[0]
    use=res.x>.5
    assert (A@use<=1).all()
    assert len(cKDTree(p[use,:2]).query_pairs(1.+CLEAR,p=np.inf))==0
    bound=res.mip_dual_bound
    bound=int(np.floor(-bound+1e-6)) if np.isfinite(bound) else None
    return res.status,p[use],bound,A.shape[0]

def work(job):
    p,L,cut=job
    q0=center(p,L)
    keep=np.abs(np.sin(2*q0[:,2]))>cut
    q=q0[keep]
    q[:,:2]=(q[:,:2]-L/2)*(1+1e-10)+L/2
    raw=q0[~keep,:2]
    base,layouts=explore((p,L,cut,False))
    alternatives=np.r_[layouts['parallel'][len(q):,:2],layouts['crosswise'][len(q):,:2]]
    # Correlated center dilation preserves existing horizontal and
    # vertical separations where a dropped tile was already axis-aligned.
    factors=(1.,1+5e-7,1+1e-5,1+1e-4,1+5e-4)
    native=np.vstack([L/2+(raw-L/2)*r for r in factors])
    offset=np.array(list(product((-.08,0.,.08),repeat=2)))
    free=(raw[:,None,:]+offset[None,:,:]).reshape(-1,2)
    result=[]
    for mode,candidates in (('native',native),('augmented',np.r_[native,alternatives,free])):
        sites=trim(candidates,q,L)
        status,chosen,ub,cliques=optimize(sites)
        output=dict(n=len(p),cut=cut,mode=mode,candidates=len(sites),fixed=len(q),
                    base_parallel=base['parallel'],base_crosswise=base['crosswise'],
                    solver=int(status),upper=None if ub is None else len(q)+ub,cliques=cliques)
        if chosen is not None:
            output['count']=len(q)+len(chosen)
            output['v20']=v=checks(np.r_[q,chosen])
            assert all(t['side'] and float(t['side'])<=L for t in v.values())
        result.append(output)
    return result

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('baseline',type=Path)
    parser.add_argument('out',type=Path)
    args=parser.parse_args()
    control=np.array([[.50,.50,0.],[.65,.63,0.],[1.505,.50,0.],[1.51,.64,0.],
                      [.5,1.505,0.],[1.51,1.51,0.]])
    s,p,ub,_=optimize(control)
    assert s==0 and len(p)==ub==4
    v=checks(p)
    assert all(t['reason']=='ok' for t in v.values())
    L=13.9920
    donors=load(args.baseline)
    jobs=[(donors[n],L,t) for n,t in product((180,181,182),(.001,.03))
          if n in donors and side(donors[n])<L]
    with ProcessPoolExecutor(4,mp_context=get_context('spawn')) as pool:
        result=[r for group in pool.map(work,jobs) for r in group]
    args.out.write_text(json.dumps(dict(control_v20=v,side=L,result=result),indent=2)+'\n')

if __name__=='__main__':
    main()
