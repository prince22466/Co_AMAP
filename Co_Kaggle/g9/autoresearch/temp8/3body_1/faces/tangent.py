"""Pressure-ranked angle updates using a sequential linear contact model."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from itertools import product
import json
import math
from pathlib import Path
import warnings
import numpy as np
from scipy.optimize import linprog
from scipy.sparse import coo_matrix
from scipy.spatial import cKDTree
from pilot import center,half,margin
from refit import checks,refit
from switch import source

PAD=3e-8

def witness(a,b,k):
    basis=np.c_[a[:,2],a[:,2]+np.pi/2,b[:,2],b[:,2]+np.pi/2]
    angle=basis[np.arange(len(k)),k]
    u=np.c_[np.cos(angle),np.sin(angle)]
    d=np.sum((a[:,:2]-b[:,:2])*u,axis=1)
    return abs(d)-half(a[:,2]-angle)-half(b[:,2]-angle),u*np.sign(d)[:,None]

def score(p,L):
    h=half(p[:,2,None])
    i,j=cKDTree(p[:,:2]).query_pairs(math.sqrt(2),output_type="ndarray").T
    return max(0.,-float(margin(p[i],p[j]).min(initial=0.)),float((h-p[:,:2]).max()),float((p[:,:2]+h-L).max()))

def build(p,L):
    n=len(p)
    i,j=cKDTree(p[:,:2]).query_pairs(1.7,output_type="ndarray").T
    a,b=p[i],p[j]
    ix=np.arange(len(i))
    all_m=np.stack([witness(a,b,np.full(len(a),k))[0] for k in range(4)],axis=1)
    k=all_m.argmax(axis=1)
    g,u=witness(a,b,k)
    step=np.array([0.,0.,1e-6])
    ai=(witness(a+step,b,k)[0]-witness(a-step,b,k)[0])/2e-6
    aj=(witness(a,b+step,k)[0]-witness(a,b-step,k)[0])/2e-6
    zidx=3*n
    r=np.r_[np.repeat(ix,7),np.arange(len(i),len(i)+4*n).repeat(3)]
    cn=np.c_[3*i,3*i+1,3*i+2,3*j,3*j+1,3*j+2,np.full(len(i),zidx)].ravel()
    ti=np.repeat(np.arange(n),4)
    d=np.tile([0,1,0,1],n)
    cw=np.c_[3*ti+d,3*ti+2,np.full(4*n,zidx)].ravel()
    h=half(p[:,2])
    dh=(half(p[:,2]+1e-6)-half(p[:,2]-1e-6))/2e-6
    dim=np.tile([-1,-1,1,1],n)
    dv=np.r_[np.c_[-u,-ai,u,-aj,-np.ones(len(i))].ravel(),
             np.c_[dim,dh[ti],-np.ones(4*n)].ravel()]
    hside=np.c_[p[:,0]-h,p[:,1]-h,L-p[:,0]-h,L-p[:,1]-h].ravel()
    rhs=np.r_[g,hside]-PAD
    mat=coo_matrix((dv,(r,np.r_[cn,cw])),shape=(len(rhs),3*n+1)).tocsc()
    return mat,rhs,i,j,ai,aj

def iterate(p,L,rank,count,cycles,seed,damped=False):
    rng=np.random.default_rng(seed)
    trace=[]
    old=score(p,L)
    n=len(p)
    all_radius=.020
    for _ in range(cycles):
        A,b,i,j,ai,aj=build(p,L)
        obj=np.r_[np.zeros(3*n),1.]
        fixed=np.tile([all_radius,all_radius,0.],n)
        with warnings.catch_warnings():
            warnings.filterwarnings("ignore",message="Unrecognized options detected")
            pressure=linprog(obj,A_ub=A,b_ub=b,bounds=[*zip(-fixed,fixed),(0,None)],method="highs",options={"threads":1})
        if pressure.x is None:
            break
        if rank=="pressure":
            dual=-pressure.ineqlin.marginals[:len(i)]
            demand=np.bincount(np.r_[i,j],weights=np.r_[dual*np.abs(ai),dual*np.abs(aj)],minlength=n)
            choose=np.argsort(demand)[-count:]
        elif rank=="random":
            choose=rng.choice(n,count,replace=False)
        else:
            choose=np.array([],int)
        rad=fixed.copy()
        rad[3*choose+2]=all_radius/2
        with warnings.catch_warnings():
            warnings.filterwarnings("ignore",message="Unrecognized options detected")
            r=linprog(obj,A_ub=A,b_ub=b,bounds=[*zip(-rad,rad),(0,None)],method="highs",options={"threads":1})
        if r.x is None:
            break
        motion=r.x[:-1].reshape(-1,3)
        betas=(1.,.25,.0625,0.) if damped and len(choose) else (1.,)
        alphas=(1.,.35) if damped else (1.,)
        moves=[]
        for a,beta in product(alphas,betas):
            q=p+motion*[a,a,a*beta]
            moves.append((score(q,L),q))
        new,q=min(moves,key=lambda v:v[0])
        if new<old-1e-12:
            p,old=q,new
            all_radius=min(.02,1.35*all_radius)
        else:
            all_radius*=.45
        trace.append((float(pressure.x[-1]),float(old)))
        if all_radius<1e-6 or old<1e-10:
            break
    return p,trace

def trial(item):
    p,key,L,rank,count,output,damped=item
    q=center(p,L)
    initial=score(q,L)
    fit,log=iterate(q,L,rank,count,18,key+13,damped)
    res=refit(center(fit,16.),16.-1e-8,.15)
    out={"source":key,"side":L,"mode":rank,"angles":count,"damped":damped,"initial":initial,
         "final":score(fit,L),"iterations":len(log),"lp_side":None if res is None else res[0]}
    if res is not None:
        out["v20"]=checks(res[1])
        if all(c["side"] is not None and float(c["side"])<16 for c in out["v20"].values()):
            np.save(output.parent/f"offer_{key}_{L}_{rank}_{count}.npy",res[1])
    return out

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("baseline",type=Path)
    parser.add_argument("anchors",type=Path)
    parser.add_argument("out",type=Path)
    parser.add_argument("--damped",action="store_true")
    args=parser.parse_args()
    anchors=[json.loads(l) for l in args.anchors.read_text().splitlines()]
    anchors=[r for r in anchors if r["weighted"] and r["n"]==242 and "overlap" in r]
    selected=[]
    seen=set()
    for r in sorted(anchors,key=lambda a:max(a["overlap"],a["wall"])):
        tag=(tuple(r["pair"]),tuple(r["params"]))
        if tag in seen:
            continue
        seen.add(tag)
        p=source(args.baseline,r)
        if p is not None:
            selected.append(p)
        if len(selected)==3:
            break
    configurations=[("fixed",0),("pressure",12),("pressure",48),("random",12),("random",48)]
    jobs=[(p,i,L,k,c,args.out,args.damped) for (i,p),L,(k,c) in product(enumerate(selected),(15.99975,15.99998),configurations)]
    with ProcessPoolExecutor(5) as pool, args.out.open("w") as stream:
        for record in pool.map(trial,jobs):
            print(json.dumps(record),file=stream,flush=True)

if __name__=="__main__":
    main()
