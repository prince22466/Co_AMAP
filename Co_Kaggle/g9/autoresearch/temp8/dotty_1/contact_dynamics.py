"""Nonlinear contact projection versus L-BFGS on mixed-bearing starts."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree

from autoresearch.common.geometry import bounds,groups,save_candidates
from .aspect_release import TARGET, make_rect
from .vacancy_relax import check, optimize, repair_fixed_axis, residual

PAD=2e-8

def rotate90(u):
    return np.stack((-u[...,1],u[...,0]),axis=-1)

def contacts(p):
    ii,jj=cKDTree(p[:,:2]).query_pairs(1.6,output_type="ndarray").T
    a=p[:,2]
    u=np.column_stack((np.cos(a),np.sin(a)))
    v=rotate90(u)
    axes=np.stack((u[ii],v[ii],u[jj],v[jj]),axis=1)
    d=p[jj,:2]-p[ii,:2]
    proj=np.einsum("nk,nak->na",d,axes)
    gidx=abs(proj).argmax(axis=1)
    ix=np.arange(len(ii))
    rr=proj[ix,gidx]
    unit=axes[ix,gidx]*np.where(rr>=0,1,-1)[:,None]
    aa=a[jj]-a[ii]
    C,S=np.cos(aa),np.sin(aa)
    violation=.5*(1+abs(C)+abs(S))+PAD-abs(rr)
    deriv=.5*(-S*np.sign(C)+C*np.sign(S))
    turn=np.einsum("nk,nk->n",d,rotate90(unit))
    # Gradient of separating distance minus support, not squared loss.
    ai=deriv+np.where(gidx<2,turn,0.)
    aj=-deriv+np.where(gidx>=2,turn,0.)
    k=violation>0
    return ii[k],jj[k],unit[k],ai[k],aj[k],violation[k]

def project(p,L,sweeps,rule,seed):
    rng=np.random.default_rng(seed)
    q=p.copy()
    best=q.copy()
    loss,_,peak=residual(q.ravel(),L)
    best_quality=(loss,peak)
    n=len(p)
    for it in range(sweeps):
        i,j,unit,ai,aj,g=contacts(q)
        if len(i):
            if rule=="free":
                rotmass=.65
            elif rule=="fixed":
                rotmass=0.
            elif rule=="cyclic":
                rotmass=.9 if it%100<25 else .12
            else:
                raise ValueError(rule)
            # Apply less correction to well-separated sites; allow interlocked
            # sites to move in a contact graph rather than a global line search.
            step=g/(2+rotmass*(ai*ai+aj*aj))
            if rule=="cyclic":
                order=rng.permutation(len(i))
                c=np.bincount(np.r_[i,j],minlength=n)
                keep=order[:max(1,int(len(order)*.62))]
                i,j,unit,ai,aj,step=(v[keep] for v in (i,j,unit,ai,aj,step))
                step*=1.3
            else:
                c=np.bincount(np.r_[i,j],minlength=n)
            norm=np.maximum(c[:,None],1)
            dp=np.column_stack([np.bincount(j,weights=step*unit[:,d],minlength=n)-
                         np.bincount(i,weights=step*unit[:,d],minlength=n) for d in (0,1)])
            da=rotmass*(np.bincount(i,weights=step*ai,minlength=n)+
                        np.bincount(j,weights=step*aj,minlength=n))
            q[:,:2]+=1.45*dp/norm
            q[:,2]+=np.clip(1.45*da/norm[:,0],-.025,.025)
        # Exact projection onto each wall given the current angles.
        h=.5*(abs(np.cos(q[:,2]))+abs(np.sin(q[:,2])))+PAD
        q[:,:2]=np.clip(q[:,:2],h[:,None],L-h[:,None])
        if it%20==19 or not len(i) or it==sweeps-1:
            loss,_,peak=residual(q.ravel(),L)
            if (loss,peak)<best_quality:
                best,best_quality=q.copy(),(loss,peak)
            if peak<5e-10:
                break
    return best,best_quality,it+1

def motif(n,trial,L):
    k=int(np.ceil(np.sqrt(n)))
    p,rect=make_rect(k,k,n,trial)
    p[:,:2]*=L/rect
    rng=np.random.default_rng(13393+trial)
    x,y=p[:,:2].T
    dx=(x-L/2)
    dy=(y-L/2)
    if trial%3==0:
        p[:,2]=np.where(dx*dy>=0,1.,-1.)*.07
    elif trial%3==1:
        p[:,2]=np.where(abs(dx)>abs(dy),1.,-1.)*.11*np.sign(dx+dy)
    else:
        p[:,2]=np.sin(dx*.57)*np.cos(dy*.71)*.14
    p+=rng.normal(0,[.01,.01,.012],p.shape)
    return p

def controls(path):
    match=next(np.asarray(r,float) for n,r in groups(path) if n==5)
    b=bounds(match)
    L=2.74
    match[:,:2]+=np.array([(L-(b[2]-b[0]))/2-b[0],(L-(b[3]-b[1]))/2-b[1]])
    p=match+np.random.default_rng(3).normal(0,.018,match.shape)
    q,(loss,peak),steps=project(p,L,1600,"free",0)
    _,side=check(q)
    if side is None:
        q,lp=repair_fixed_axis(q)
        _,side=check(q) if lp is not None and lp<L else (None,None)
    assert side is not None and side<L
    return dict(pinned_v20_side=side,soft_loss=loss,peak=peak,sweeps=steps)

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("baseline",type=Path)
    parser.add_argument("out",type=Path)
    parser.add_argument("--trials",type=int,default=5)
    parser.add_argument("--sweeps",type=int,default=1600)
    args=parser.parse_args()
    args.out.mkdir(parents=True,exist_ok=True)
    records,offers=[],{}
    ctl=controls(args.baseline)
    print(ctl,flush=True)
    for n,L in ((75,8.9573),(318,TARGET)):
        for t in range(args.trials):
            p=motif(n,t,L)
            for arm in ("free","fixed","cyclic","lbfgs"):
                if arm=="lbfgs":
                    q,steps,quality=optimize(p,L,args.sweeps)
                else:
                    q,quality,steps=project(p,L,args.sweeps,arm,t)
                q,lp=repair_fixed_axis(q)
                row=dict(n=n,L=L,trial=t,arm=arm,steps=steps,loss=quality[0],
                         peak=quality[1],lp=lp)
                if lp is not None and lp<np.ceil(L)-1e-7:
                    rows,side=check(q)
                    row["side"]=side
                    if rows is not None and side < np.ceil(L)-1e-7 and (n not in offers or side<offers[n][0]):
                        offers[n]=(side,rows)
                records.append(row)
                print(row,flush=True)
    save_candidates(args.out/"offers.csv",{n:o[1] for n,o in offers.items()})
    payload=dict(baseline_sha256=hashlib.sha256(args.baseline.read_bytes()).hexdigest(),
                 controls=ctl,records=records,offers={n:o[0] for n,o in offers.items()})
    (args.out/"receipt.json").write_text(json.dumps(payload,indent=2)+"\n")

if __name__=="__main__":
    main()
