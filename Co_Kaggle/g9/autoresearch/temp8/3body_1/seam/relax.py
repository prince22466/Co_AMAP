"""Repair soft seam starts by moving both centers and angles, then check v20."""
import argparse
import csv
import hashlib
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np
from scipy.optimize import minimize
from scipy.spatial import cKDTree
from pilot import center, half, margin
from refit import refit, checks

def relax(p,length,iterations=600,budget=.30,angle_budget=.14,angle_hold=None, vertical_joins=None):
    n=len(p)
    pairs=cKDTree(p[:,:2]).query_pairs(2**.5*(1+2*budget),output_type="ndarray")
    i,j=pairs.T
    hp=2e-6
    factor=1e-6
    vx=np.array([0,0,hp])
    side_pad=2e-8
    vi,vj,sign=(np.array([],int),np.array([],int),np.array([])) if vertical_joins is None else vertical_joins
    def loss(x):
        q=x.reshape(-1,3)
        qa,qb=q[i],q[j]
        d=qa[:,:2]-qb[:,:2]
        a,b=qa[:,2],qb[:,2]
        angles=np.c_[a,a+np.pi/2,b,b+np.pi/2]
        u=np.stack([np.cos(angles),np.sin(angles)],axis=2)
        dproj=np.einsum("ic,ikc->ik",d,u)
        g=np.abs(dproj)-half(a[:,None]-angles)-half(b[:,None]-angles)
        ax=g.argmax(axis=1)
        ix=np.arange(len(ax))
        z=g[ix,ax]
        harm=np.maximum(side_pad-z,0.)
        keep=harm>0
        # Central difference only for angle components, and only on active
        # contacts; position derivatives are analytic.
        aa,bb=qa[keep],qb[keep]
        ang_i=(margin(aa+vx,bb)-margin(aa-vx,bb))/(2*hp)
        ang_j=(margin(aa,bb+vx)-margin(aa,bb-vx))/(2*hp)
        grad=2*factor*(q-p)
        du=u[ix,ax][keep]*np.sign(dproj[ix,ax][keep])[:,None]
        np.add.at(grad,i[keep],-2*harm[keep,None]*np.c_[du,ang_i])
        np.add.at(grad,j[keep],-2*harm[keep,None]*np.c_[-du,ang_j])
        h=half(q[:,2,None])
        low=np.maximum(h-q[:,:2]+side_pad,0)
        high=np.maximum(q[:,:2]+h-length+side_pad,0)
        dh=(half(q[:,2]+hp)-half(q[:,2]-hp))/(2*hp)
        grad[:,:2]+=2*(high-low)
        grad[:,2]+=2*(high+low).sum(axis=1)*dh
        v=harm@harm+np.sum(low*low)+np.sum(high*high)+factor*np.sum((q-p)**2)
        # Enforce sufficient separation on the global y axis for these
        # selected horizontal edges: not just a starting perturbation.
        seam=np.maximum(h[vi,0]+h[vj,0]-sign*(q[vj,1]-q[vi,1])+side_pad,0.)
        np.add.at(grad[:,1],vi,2*seam*sign)
        np.add.at(grad[:,1],vj,-2*seam*sign)
        np.add.at(grad[:,2],vi,2*seam*dh[vi])
        np.add.at(grad[:,2],vj,2*seam*dh[vj])
        v+=seam@seam
        return v,grad.ravel()
    dx=np.tile([budget,budget,angle_budget],n)
    limits=list(zip(p.ravel()-dx,p.ravel()+dx))
    for ix,value in (angle_hold or {}).items():
        limits[3*ix+2]=(value-.018,value+.018)
    q=minimize(loss,p.ravel(),jac=True,method="L-BFGS-B",bounds=limits,
               options={"maxiter":iterations,"ftol":1e-13,"gtol":1e-9}).x.reshape(-1,3)
    h=half(q[:,2,None])
    wall=max(float((h-q[:,:2]).max()),float((q[:,:2]+h-length).max()),0.)
    overlap=max(0.,-float(margin(q[i],q[j]).min(initial=0.)))
    return q,overlap,wall

def run(job):
    path,length,incumbent,output=job
    p=center(np.load(path),length)
    q,overlap,wall=relax(p,length)
    ans=refit(center(q,incumbent),incumbent-1e-8,.18)
    line={"file":path.name,"target":length,"remaining_overlap":overlap,"remaining_wall":wall,"lp_side":None if ans is None else ans[0]}
    if ans is not None:
        line["checks"]=checks(ans[1])
        if all(c["side"] is not None and float(c["side"])<incumbent for c in line["checks"].values()):
            n=len(q)
            dest=output/f"offer_{path.stem}_{length:.6f}.csv"
            with dest.open("w",newline="") as stream:
                w=csv.writer(stream); w.writerow(["id","n","square_id","x","y","angle"])
                w.writerows([n*(n-1)//2+i,n,i,*map(lambda x:format(x,".16g"),pose)] for i,pose in enumerate(ans[1]))
            line["offer"]=dest.name
    return line

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("starts",type=Path)
    parser.add_argument("output",type=Path)
    parser.add_argument("target",type=float)
    parser.add_argument("incumbent",type=float)
    args=parser.parse_args()
    args.output.mkdir()
    with (args.starts/"trials.jsonl").open() as stream:
        recorded=[json.loads(line) for line in stream]
    seeds=[]
    fingerprints=set()
    for r in sorted((r for r in recorded if "layout" in r),
                    key=lambda r:(r["max_sampled_overlap"],r["bbox"])):
        p=np.round(np.load(args.starts/Path(r["layout"]).name),9)
        canonical=p[np.lexsort(p.T)]
        digest=hashlib.sha256(canonical.tobytes()).digest()
        if digest not in fingerprints:
            seeds.append(r)
            fingerprints.add(digest)
        if len(seeds)==8:
            break
    jobs=[(args.starts/Path(r["layout"]).name,length,args.incumbent,args.output)
          for r in seeds for length in (args.target,args.incumbent-0.00025)]
    with ProcessPoolExecutor(4) as pool, (args.output/"relax.jsonl").open("w") as stream:
        for record in pool.map(run,jobs):
            print(json.dumps(record),file=stream,flush=True)
    print(f"{len(jobs)} relaxations")

if __name__=="__main__":
    main()
