"""Grow six new tiles jointly in a sub-13 layout, then try strict unit refit."""
import argparse
import csv
from concurrent.futures import ProcessPoolExecutor
from itertools import product
import json
import math
from pathlib import Path
import numpy as np
from scipy.optimize import minimize
from scipy.spatial import cKDTree
from closure import load
from pilot import center,half
from refit import checks,refit

def axes_gap(a,b,sa,sb,return_u=False):
    d=a[:,:2]-b[:,:2]
    h=a[:,2];k=b[:,2]
    angles=np.c_[h,h+np.pi/2,k,k+np.pi/2]
    u=np.stack([np.cos(angles),np.sin(angles)],axis=2)
    dproj=np.einsum("ic,ikc->ik",d,u)
    g=np.abs(dproj)-sa[:,None]*half(h[:,None]-angles)-sb[:,None]*half(k[:,None]-angles)
    ix=np.arange(len(a))
    j=g.argmax(axis=1)
    if return_u:
        return g[ix,j],u[ix,j]*np.sign(dproj[ix,j])[:,None]
    return g[ix,j]

def repair(p,s,L,steps,budget):
    i,j=cKDTree(p[:,:2]).query_pairs(math.sqrt(2)*(1+2*budget),output_type="ndarray").T
    ds=np.array([0,0,1e-6])
    pad=2e-8
    fidelity=5e-7
    def objective(x):
        a=x.reshape(-1,3)
        pa,pb=a[i],a[j]
        si,sj=s[i],s[j]
        gap,u=axes_gap(pa,pb,si,sj,True)
        d=np.maximum(0.,pad-gap)
        ix=d>0.
        pa,pb=pa[ix],pb[ix]
        si,sj=si[ix],sj[ix]
        da=(axes_gap(pa+ds,pb,si,sj)-axes_gap(pa-ds,pb,si,sj))/2e-6
        db=(axes_gap(pa,pb+ds,si,sj)-axes_gap(pa,pb-ds,si,sj))/2e-6
        gradient=2*fidelity*(a-p)
        np.add.at(gradient,i[ix],-2*d[ix,None]*np.c_[u[ix],da])
        np.add.at(gradient,j[ix],-2*d[ix,None]*np.c_[-u[ix],db])
        h=half(a[:,2])*s
        dh=(half(a[:,2]+1e-6)-half(a[:,2]-1e-6))*s/2e-6
        wall1=np.maximum(0.,h[:,None]-a[:,:2]+pad)
        wall2=np.maximum(0.,a[:,:2]+h[:,None]-L+pad)
        gradient[:,:2]+=2*(wall2-wall1)
        gradient[:,2]+=2*(wall1+wall2).sum(axis=1)*dh
        value=d@d+np.sum(wall1*wall1+wall2*wall2)+fidelity*np.sum((a-p)**2)
        return value,gradient.ravel()
    dx=np.tile([budget,budget,.25],len(p))
    r=minimize(objective,p.ravel(),jac=True,method="L-BFGS-B",
               bounds=list(zip(p.ravel()-dx,p.ravel()+dx)),
               options={"maxiter":steps,"ftol":1e-14,"gtol":1e-9})
    return r.x.reshape(-1,3)

def insertion_candidates(p,s,L,new_size,rng,angle):
    v=np.arange(.27,L-.25,.20)
    xy=np.array(list(product(v,v)))+rng.uniform(-.06,.06,(len(v)**2,2))
    t=np.array(angle)
    pts=np.concatenate([np.c_[xy,np.full(len(xy),a)] for a in t])
    h=half(pts[:,2])*new_size
    wall=np.minimum(pts[:,:2],L-pts[:,:2]).min(axis=1)-h
    neighbors=min(12,len(p))
    if not neighbors:
        return pts,wall
    nearest=cKDTree(p[:,:2]).query(pts[:,:2],k=list(range(1,neighbors+1)))[1]
    near=p[nearest.ravel()]
    gap=axes_gap(np.repeat(pts,neighbors,axis=0),near,
                 np.full(len(near),new_size),s[nearest.ravel()]).reshape(-1,neighbors)
    return pts,np.minimum(wall,gap.min(axis=1))

def recenter_full(p,L):
    h=half(p[:,2,None])
    return max(0.,float((h-p[:,:2]).max()),float((p[:,:2]+h-L).max()))

def run(job):
    core,initial,key,L,mode,output=job
    rng=np.random.default_rng(key)
    p=center(core,L)
    n=163
    s=np.ones(len(p))
    inserted=n-len(p)
    for _ in range(inserted):
        pts,gap=insertion_candidates(p,s,L,initial,rng,[0.,np.pi/4,-.17,.17])
        top=np.argsort(gap)[-8:]
        i=int(rng.choice(top)) if key else int(top[-1])
        p=np.r_[p,pts[i:i+1]]
        s=np.r_[s,initial]
    recorded=[]
    for t in (initial,.58,.72,.84,.93,1.) if inserted else (1.,)*6:
        if inserted and t<initial:continue
        if inserted:s[-inserted:]=t
        p=repair(p,s,L,550,.27)
        i,j=cKDTree(p[:,:2]).query_pairs(math.sqrt(2),output_type="ndarray").T
        gap=axes_gap(p[i],p[j],s[i],s[j])
        recorded.append(dict(size=t,overlap=max(0.,-float(gap.min(initial=0.)))))
    assert len(p)==n and np.all(s==1.)
    r=refit(center(p,13.),13.-1e-8,.11)
    row={"mode":mode,"initial":initial,"key":key,"target":L,"steps":recorded,"final_wall":recenter_full(p,L),
         "lp_side":None if r is None else r[0]}
    if r is not None:
        row["v20"]=checks(r[1])
        if all(c["side"] is not None and float(c["side"])<13. for c in row["v20"].values()):
            dst=output.parent/f"offer_{mode}_{initial}_{key}_{L}.csv"
            with dst.open("w",newline="") as stream:
                writer=csv.writer(stream)
                writer.writerow(("id","n","square_id","x","y","angle"))
                for i,q in enumerate(r[1]):
                    writer.writerow([n*(n-1)//2+i,n,i,*[format(u,".16g") for u in q]])
            row["offer"]=dst.name
    return row

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("baseline",type=Path)
    parser.add_argument("output",type=Path)
    args=parser.parse_args()
    p=load(args.baseline)
    jobs=[(p[n],s,i,L,f"donor_{n}",args.output) for n,s,i,L in product((155,157),(.32,.54),(0,1,2),(12.99,12.9997))]
    xy=np.array([(x+.5,y+.5,0.) for x,y in product(range(13),repeat=2)])
    for key,L in product(range(3),(12.99,12.9997)):
        rng=np.random.default_rng(key)
        grid=xy[np.sort(rng.choice(169,163,replace=False))]
        jobs.append((grid,1.,key,L,"vacancy_control",args.output))
    with ProcessPoolExecutor(5) as pool:
        report=list(pool.map(run,jobs))
    args.output.write_text(json.dumps(report,indent=2)+"\n")

if __name__=="__main__":
    main()
