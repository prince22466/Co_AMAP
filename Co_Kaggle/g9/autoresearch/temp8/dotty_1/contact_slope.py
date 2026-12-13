"""Measure first-order box shrinkage with rotating full-vertex contacts."""
import argparse
import hashlib
import json
import math
from pathlib import Path

import numpy as np
from scipy.optimize import linprog
from scipy.sparse import coo_matrix, hstack, vstack, csr_matrix
from scipy.spatial import cKDTree

from autoresearch.common.geometry import groups,save_candidates
from autoresearch.common.score_official import verify
from .vacancy_relax import check, repair_uniform, residual

CORNER=np.array([[-.5,-.5],[-.5,.5],[.5,-.5],[.5,.5]])
PAD=2e-8

def perp(u):
    return np.stack((-u[...,1],u[...,0]),axis=-1)

def axes(a):
    u=np.column_stack((np.cos(a),np.sin(a)))
    return u,perp(u)

def vertices(p):
    u,v=axes(p[:,2])
    return u[:,None,:]*CORNER[:,0,None]+v[:,None,:]*CORNER[:,1,None]

def model(p,L):
    n=len(p)
    u,v=axes(p[:,2])
    h=vertices(p)
    ii,jj=cKDTree(p[:,:2]).query_pairs(1.65,output_type="ndarray").T
    # Candidate base axes; projecting the other body's four vertices
    # directly avoids taking a derivative through |sin| at parallel contacts.
    a=np.stack((u[ii],v[ii],u[jj],v[jj]),axis=1)
    d=p[jj,:2]-p[ii,:2]
    pr=np.einsum("nk,nak->na",d,a)
    choice=np.argmax(abs(pr),axis=1)
    i=np.where(choice<2,ii,jj)
    j=np.where(choice<2,jj,ii)
    selected=a[np.arange(len(i)),choice]
    d=p[j,:2]-p[i,:2]
    selected*=np.where(np.einsum("nk,nk->n",d,selected)>=0,1,-1)[:,None]
    other=d[:,None]+h[j]
    gpair=np.einsum("nck,nk->nc",other,selected)-.5
    gi=np.einsum("nck,nk->nc",other,perp(selected))
    gj=np.einsum("nck,nk->nc",perp(h[j]),selected)
    # g >= PAD; LP receives -grad(g) delta <= g-PAD.
    pairval=np.stack((np.broadcast_to(selected[:,None,0],gi.shape),
                      np.broadcast_to(selected[:,None,1],gi.shape),-gi,
                     -np.broadcast_to(selected[:,None,0],gi.shape),
                     -np.broadcast_to(selected[:,None,1],gi.shape),-gj),axis=-1)
    cols=np.column_stack((3*i,3*i+1,3*i+2,3*j,3*j+1,3*j+2))
    pc=np.repeat(cols,4,axis=0).ravel()
    pr=np.repeat(np.arange(gpair.size),6)
    points=p[:,None,:2]+h
    rows=gpair.size+np.arange(n*16)
    mat=np.arange(n)[:,None,None,None]*3+np.broadcast_to(np.arange(2)[None,None,:,None],(n,4,2,2))
    angle=np.repeat(np.arange(n)*3+2,16)
    lid=np.full(n*16,3*n)
    dtheta=np.broadcast_to(perp(h)[...,None],(n,4,2,2)).ravel()
    wallsgn=np.tile((-1.,1.),n*8)
    wallv=np.column_stack((wallsgn,wallsgn*dtheta,np.tile((0.,-1.),n*8))).ravel()
    wallcols=np.column_stack((mat.ravel(),angle,lid)).ravel()
    wallg=np.stack((points,L-points),axis=-1).ravel()
    A=coo_matrix((np.r_[pairval.ravel(),wallv],
         (np.r_[pr,np.repeat(rows,3)],np.r_[pc,wallcols])),
         shape=(gpair.size+n*16,3*n+1)).tocsr()
    return A,np.r_[gpair.ravel(),wallg]-PAD

def solve(p,L,free,steps):
    radius=.024
    accepted=0
    predicted_max=0.
    for _ in range(steps):
        A,b=model(p,L)
        cost=np.r_[np.zeros(p.size),1.]
        bounds=[(-radius,radius),(-radius,radius),(-radius,radius) if free else (0.,0.)]*len(p)
        limit=bounds+[(-radius,0.)]
        if free:
            n=len(p)
            rows=np.arange(2*n)
            ids=np.arange(n)
            damp=coo_matrix((np.r_[np.ones(n),-np.ones(n),-np.ones(2*n)],
                (np.r_[rows,rows],np.r_[3*ids+2,3*ids+2,3*n+1+ids,3*n+1+ids])),
                shape=(2*n,4*n+1)).tocsr()
            A=vstack((hstack((A,csr_matrix((A.shape[0],n)))),damp),format="csr")
            b=np.r_[b,np.zeros(2*n)]
            cost=np.r_[cost,np.full(n,.003)]
            limit.extend([(0.,radius)]*n)
        opt=linprog(cost,A_ub=A,b_ub=b,bounds=limit,method="highs",
                    options={"primal_feasibility_tolerance":1e-9})
        if not opt.success or opt.x[p.size]>=-2e-9:
            break
        predicted_max=max(predicted_max,-opt.x[p.size])
        delta=opt.x[:p.size].reshape(-1,3)
        for k in range(14):
            frac=2.**-k
            q=p+frac*delta
            newL=L+frac*opt.x[p.size]
            peak=residual(q.ravel(),newL)[2]
            # Require positive SAT/wall clearance, allowing tiny arithmetic drift.
            if peak<=2e-9:
                p,L=q,newL
                radius=min(.024,radius*(1.15 if k==0 else .7))
                accepted+=1
                break
        else:
            radius*=.25
            if radius<1e-7:
                break
    return p,L,dict(steps_accepted=accepted,max_lp_predicted_step=predicted_max)

def normalize(p):
    fixed,_=repair_uniform(p)
    # Double the solver guard band to start genuinely feasible.
    fixed[:,:2]*=1+1e-7
    xy=fixed[:,None,:2]+vertices(fixed)
    fixed[:,:2]-=xy.min(axis=(0,1))-2*PAD
    xy=fixed[:,None,:2]+vertices(fixed)
    return fixed,float(xy.max()+2*PAD)

def control():
    refs=np.array([[.76,.66,.01],[2.12,.9,.09],[1.35,2.1,-.20]])
    L=3.0
    A,b=model(refs,L)
    d=np.random.default_rng(550).normal(size=refs.size+1)
    eps=1e-7
    _,b2=model(refs+eps*d[:-1].reshape(-1,3),L+eps*d[-1])
    err=float(np.max(abs((b2-b)/eps+A@d)))
    assert err<2e-6,err
    p=np.asarray([[.5,.5,0.],[1.68,.64,0.],[.63,1.67,0.],[1.68,1.69,0.]])
    p,L=normalize(p)
    q,newL,_=solve(p,L,True,18)
    _,side=check(q)
    assert side is not None and 2.0<=side<2.00001
    return {"jacobian_max_error":err,"slack_grid_start":L,"verified_side":side}

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("baseline",type=Path)
    parser.add_argument("out",type=Path)
    parser.add_argument("--steps",type=int,default=10)
    parser.add_argument("--max-n",type=int,default=160)
    args=parser.parse_args()
    args.out.mkdir(parents=True,exist_ok=True)
    records,offers=[],{}
    ctl=control()
    for n,r in groups(args.baseline):
        if n>args.max_n:
            break
        if n<6 or n in (28,65,106,155):
            continue
        p=np.array(r,dtype=float)
        old=verify((n,r))
        if old[2] is None:
            continue
        base=float(old[2])
        p,start=normalize(p)
        for free in (False,True):
            q,L,stats=solve(p.copy(),start,free,args.steps)
            stats.update(n=n,free_angles=free,base=base,start=start,final_box=L)
            if L < base-1e-7:
                rows,side=check(q)
                stats["exact_side"]=side
                if side is not None and side < base-1e-7 and (n not in offers or side<offers[n][0]):
                    offers[n]=(side,rows,(base-side)/math.sqrt(n))
                print(stats,flush=True)
            records.append(stats)
    result=dict(baseline_sha256=hashlib.sha256(args.baseline.read_bytes()).hexdigest(),
                control=ctl,records=records,offers={n:o[0] for n,o in offers.items()},
                verified_gain=math.fsum(o[2] for o in offers.values()))
    save_candidates(args.out/"offers.csv",{n:o[1] for n,o in offers.items()})
    (args.out/"receipt.json").write_text(json.dumps(result,indent=2)+"\n")
    print("trials",len(records),"verified_gain",result["verified_gain"],"cases",result["offers"])

if __name__=="__main__":
    main()
