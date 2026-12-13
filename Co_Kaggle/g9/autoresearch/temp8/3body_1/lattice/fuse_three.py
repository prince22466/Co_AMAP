"""Finite three-bearing occupancy with edge and triangle constraints."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from itertools import product
from multiprocessing import get_context
import json
from pathlib import Path
import numpy as np
from scipy.optimize import Bounds, LinearConstraint, milp
from scipy.sparse import coo_matrix
from fuse import edges, optimum, variant
from refit import checks

def model(p,q,r):
    a,b,c=len(p),len(q),len(r)
    g,h,k=edges(p,q,2e-8),edges(p,r,2e-8),edges(q,r,2e-8)
    rows=[]
    for mesh,i,j in ((g,0,a),(h,0,a+b),(k,a,a+b)):
        x,y=mesh.nonzero()
        rows.extend(zip(x+i,y+j))
    edge_count=len(rows)
    for i in range(a):
        js=g.indices[g.indptr[i]:g.indptr[i+1]]
        cs=set(h.indices[h.indptr[i]:h.indptr[i+1]])
        for j in js:
            for z in k.indices[k.indptr[j]:k.indptr[j+1]]:
                if z in cs:
                    rows.append((i,a+j,a+b+z))
    i=np.repeat(np.arange(len(rows)),[len(t) for t in rows])
    j=[x for t in rows for x in t]
    matrix=coo_matrix((np.ones(len(j)),(i,j)),shape=(len(rows),a+b+c)).tocsc()
    return matrix,len(rows)-edge_count

def solve(pieces,secs=4.):
    A,triples=model(*pieces)
    N=A.shape[1]
    result=milp(-np.ones(N),integrality=np.ones(N),bounds=Bounds(0,1),
                constraints=LinearConstraint(A,-np.inf,1),
                options={'time_limit':secs,'mip_rel_gap':0.})
    if result.x is None:
        return int(result.status),None,None,triples
    use=(result.x>.5)
    assert np.max(A@use)<=1.
    bound=getattr(result,'mip_dual_bound',None)
    bound=int(np.floor(-bound+1e-6)) if bound is not None and np.isfinite(bound) else None
    return int(result.status),use,bound,triples

def work(job):
    L,ab,third=job
    p,q=variant(L,(*ab[0],False)),variant(L,ab[1])
    r=variant(L,third)
    pair=optimum(edges(p,q,2e-8))
    status,use,upper,triangles=solve((p,q,r))
    out=dict(L=L,third=third,pair=pair,triangles=triangles,status=status,upper=upper)
    if use is not None:
        count=int(use.sum())
        out['count']=count
        out['by_bank']=np.add.reduceat(use.astype(int),[0,len(p),len(p)+len(q)]).tolist()
        if count>=pair:
            out['v20']=v=checks(np.r_[p,q,r][use])
            assert all(x['side'] is not None and float(x['side'])<=L for x in v.values())
    return out

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('two_pool_receipt',type=Path)
    parser.add_argument('out',type=Path)
    args=parser.parse_args()
    p=np.array([[.5,.5,0.],[1.5001,.5,0.]])
    q=np.array([[1.5001,.5,0.],[2.5002,.5,0.]])
    r=np.array([[1.5001,.5,0.],[3.5003,.5,0.]])
    s,mask,ub,t=solve((p,q,r))
    assert s==0 and mask.sum()==ub==4 and t==1
    v=checks(np.r_[p,q,r][mask])
    assert all(x['reason']=='ok' for x in v.values())
    source=json.loads(args.two_pool_receipt.read_text())['cases'][1:]
    jobs=[(d['side'],d['sources'],(t,f,.5,False)) for d in source
          for t,f in product((0.,.04,.24,.42),(.25,.75))]
    with ProcessPoolExecutor(4,mp_context=get_context("spawn")) as pool:
        cases=list(pool.map(work,jobs))
    args.out.write_text(json.dumps(dict(control_v20=v,cases=cases),indent=2)+'\n')

if __name__=='__main__':
    main()
