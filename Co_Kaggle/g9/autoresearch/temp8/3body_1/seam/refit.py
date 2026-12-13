"""Refit finite-pool hits with fixed-angle separation LPs and exact v20."""
from io import StringIO
import numpy as np
import pandas as pd
from scipy.optimize import linprog
from scipy.sparse import coo_matrix
from scipy.spatial import cKDTree
from pilot import half

def separating_axes(p,i,j):
    a=p[i,2]; b=p[j,2]
    all_angles=np.stack([a,a+np.pi/2,b,b+np.pi/2],axis=1)
    u=np.stack([np.cos(all_angles),np.sin(all_angles)],axis=2)
    d=np.einsum("ic,ikc->ik",p[i,:2]-p[j,:2],u)
    h=half(a[:,None]-all_angles)+half(b[:,None]-all_angles)
    k=(np.abs(d)-h).argmax(axis=1)
    ind=np.arange(len(k))
    signs=np.where(d[ind,k]>=0,1,-1)
    return u[ind,k]*signs[:,None], h[ind,k]

def refit(p,side,budget,clearance=3e-8):
    n=len(p)
    i,j=cKDTree(p[:,:2]).query_pairs(2**.5+2*2**.5*budget,output_type="ndarray").T
    u,h=separating_axes(p,i,j)
    # Choose the least restrictive axis in the starting layout, then keep
    # every chosen separating face a hard constraint throughout the LP.
    k=len(i)
    ix=np.r_[np.arange(k).repeat(4),np.arange(k,k+2*n).repeat(2)]
    jx=np.r_[np.c_[2*i,2*i+1,2*j,2*j+1].ravel(),
             np.c_[np.arange(2*n),np.full(2*n,2*n)].ravel()]
    vx=np.r_[np.c_[-u,u].ravel(),np.tile([1,-1],2*n)]
    ht=np.repeat(half(p[:,2]),2)
    mat=coo_matrix((vx,(ix,jx)),shape=(k+2*n,2*n+1)).tocsc()
    pos=p[:,:2].ravel()
    lower=np.maximum(ht+clearance,pos-budget)
    upper=pos+budget
    if np.any(lower>upper):return None
    r=linprog(np.r_[np.zeros(2*n),1],A_ub=mat,b_ub=np.r_[-h-clearance,-ht-clearance],
              bounds=[*zip(lower,upper),(0,side)],method="highs")
    return None if r.x is None else (float(r.x[-1]),np.c_[r.x[:-1].reshape(-1,2),p[:,2]])

def checks(p):
    from autoresearch.common.metric_v20 import evaluate_single_puzzle
    names=["square_id","x","y","angle"]
    rows=[dict(zip(names,[str(i),*[format(x,".16g") for x in q]])) for i,q in enumerate(p)]
    initial=pd.DataFrame(rows)
    text=initial.to_csv(index=False)
    results={}
    for name in ("decimal","round_trip","default"):
        data=rows if name=="decimal" else pd.read_csv(StringIO(text),float_precision=None if name=="default" else name).astype(str).to_dict("records")
        _,value,side,reason=evaluate_single_puzzle(len(rows),data)
        results[name]={"side":side,"reason":reason,"score":value}
    return results
