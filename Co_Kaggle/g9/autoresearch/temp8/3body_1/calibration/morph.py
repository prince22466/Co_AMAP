"""Disk-to-square homotopy with a matched full-square control."""
import argparse
import csv
from concurrent.futures import ProcessPoolExecutor
from itertools import product
import json
from pathlib import Path
import numpy as np
from scipy.optimize import minimize
from global28 import generate,GOAL,S13
from pilot import center,half,margin
from refit import checks,refit

def gaps(a,b,t):
    d=a[:,:2]-b[:,:2]
    A=a[:,2];B=b[:,2]
    if t==0:
        return np.linalg.norm(d,axis=1)-1
    angles=np.c_[A,A+np.pi/2,B,B+np.pi/2,np.arctan2(d[:,1],d[:,0])]
    u=np.stack([np.cos(angles),np.sin(angles)],axis=2)
    separation=np.abs(np.einsum("ic,ikc->ik",d,u))
    widths=(1-t)+t*(half(A[:,None]-angles)+half(B[:,None]-angles))
    return (separation-widths).max(axis=1)

def step(p,L,t):
    n=len(p)
    i,j=np.triu_indices(n,1)
    eps=1e-6
    D=np.eye(3)*eps
    def loss(x):
        q=x.reshape(-1,3)
        a,b=q[i],q[j]
        gap=gaps(a,b,t)
        e=np.maximum(3e-8-gap,0.)
        live=e>0
        ap,bp=a[live],b[live]
        gradient=np.zeros_like(q)
        da=np.array([(gaps(ap+d,bp,t)-gaps(ap-d,bp,t))/(2*eps) for d in D]).T
        db=np.array([(gaps(ap,bp+d,t)-gaps(ap,bp-d,t))/(2*eps) for d in D]).T
        np.add.at(gradient,i[live],-2*e[live,None]*da)
        np.add.at(gradient,j[live],-2*e[live,None]*db)
        h=.5*(1-t)+t*half(q[:,2,None])
        hgrad=t*(half(q[:,2]+eps)-half(q[:,2]-eps))/(2*eps)
        low=np.maximum(h-q[:,:2]+3e-8,0.)
        high=np.maximum(q[:,:2]+h-L+3e-8,0.)
        gradient[:,:2]+=2*(high-low)
        gradient[:,2]+=2*(high+low).sum(axis=1)*hgrad
        return float(e@e+np.sum(low*low)+np.sum(high*high)),gradient.ravel()
    d=np.tile([.65,.65,.40],n)
    r=minimize(loss,p.ravel(),jac=True,method="L-BFGS-B",bounds=list(zip(p.ravel()-d,p.ravel()+d)),
               options={"maxiter":750,"ftol":1e-13,"gtol":1e-9})
    return r.x.reshape(-1,3),float(r.fun)

def run(item):
    mode,key,mode_morph,out=item
    q=generate(mode,key)
    walls=(6.18,6.08,5.99,5.90,5.85,GOAL)
    shapes=(0.,.20,.47,.72,1.,1.) if mode_morph else (1.,)*6
    stage=[]
    fits=[]
    for L,t in zip(walls,shapes):
        q,err=step(center(q,L),L,t)
        stage.append(dict(side=L,square_share=t,loss=err))
        if t!=1. or L>5.85:
            continue
        r=refit(center(q,6.2),6.2,.19)
        if r is not None:
            v=checks(r[1])
            if all(x["side"] is not None for x in v.values()):
                side=max(float(x["side"]) for x in v.values())
                fits.append(side)
                if side<S13-2e-7:
                    dst=out/f"offer_{mode}_{key}_{mode_morph}_{L}.csv"
                    with dst.open("w",newline="") as stream:
                        writer=csv.writer(stream)
                        writer.writerow(("id","n","square_id","x","y","angle"))
                        for i,q in enumerate(r[1]):
                            writer.writerow([28*27//2+i,28,i,*[format(u,".16g") for u in q]])
    return dict(mode=mode,key=key,morph=mode_morph,stages=stage,
                best_exact=min(fits,default=None))

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out",type=Path)
    args=parser.parse_args()
    args.out.mkdir()
    specs=list(product(("latin","staggered","fault"),range(10),(False,True)))
    with ProcessPoolExecutor(5) as pool, (args.out/"trials.jsonl").open("w") as stream:
        for record in pool.map(run,[(*s,args.out) for s in specs]):
            print(json.dumps(record),file=stream,flush=True)

if __name__=="__main__":
    main()
