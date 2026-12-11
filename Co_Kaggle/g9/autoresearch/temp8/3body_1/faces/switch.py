"""Switch a bounded number of near-contact faces in a fixed-angle MILP."""
import argparse
import csv
from concurrent.futures import ProcessPoolExecutor
from itertools import product
import json
import math
from pathlib import Path
import warnings
import numpy as np
from scipy.optimize import Bounds,LinearConstraint,linprog,milp
from scipy.sparse import coo_matrix
from scipy.spatial import cKDTree
from pilot import center,half,valid_box
from refit import checks
from relax import relax
from mobile import load,rotate
from weighted import select

PAD=3e-8

def matrix(p,limit,budget,number,seconds,rank_pressure=False):
    n=len(p)
    ht=half(p[:,2])
    lo=np.maximum(p[:,:2]-budget,ht[:,None]+PAD)
    hi=np.minimum(p[:,:2]+budget,limit-ht[:,None]-PAD)
    if np.any(lo>hi):
        return "outside_trust",None,0,0
    pairs=cKDTree(p[:,:2]).query_pairs(math.sqrt(2)*(1+2*budget),output_type="ndarray")
    i,j=pairs.T
    a,b=p[i,2],p[j,2]
    angles=np.c_[a,a+np.pi/2,b,b+np.pi/2,a+np.pi,a+3*np.pi/2,b+np.pi,b+3*np.pi/2]
    norms=np.stack([np.cos(angles),np.sin(angles)],axis=2)
    d=np.einsum("ic,ikc->ik",p[i,:2]-p[j,:2],norms)
    h=half(a[:,None]-angles)+half(b[:,None]-angles)+PAD
    value=d-h
    selected=value.argmax(axis=1)
    min_delta=lo[i]-hi[j]
    max_delta=hi[i]-lo[j]
    maxproj=np.sum(norms*np.where(norms>=0,max_delta[:,None,:],min_delta[:,None,:]),axis=2)
    minproj=np.sum(norms*np.where(norms>=0,min_delta[:,None,:],max_delta[:,None,:]),axis=2)
    possible=maxproj>=h
    aidx=np.arange(len(i))
    near=np.abs(value[aidx,selected])<.08
    # Count genuine face changes only; a nearby parallel axis keeps the same seam.
    options=[]
    for t,chosen in enumerate(selected):
        cols=[int(chosen)]
        if near[t]:
            for k in sorted(np.flatnonzero(possible[t]),key=lambda k:value[t,k],reverse=True):
                if all(norms[t,k]@norms[t,jj]<np.cos(np.pi/12) for jj in cols):
                    cols.append(int(k))
        options.append(cols)
    # Easiest alternate axes first, restricted to close original contacts.
    can=[x for x in range(len(options)) if len(options[x])>1]
    importance=np.zeros(len(i))
    if rank_pressure and number:
        chosen=norms[aidx,selected]
        lo_data=np.c_[-chosen,chosen,-np.ones(len(i))]
        col=np.c_[2*i,2*i+1,2*j,2*j+1,np.full(len(i),2*n)]
        lp_matrix=coo_matrix((lo_data.ravel(),(np.repeat(aidx,5),col.ravel())),
                             shape=(len(i),2*n+1)).tocsc()
        with warnings.catch_warnings():
            warnings.filterwarnings("ignore",message="Unrecognized options detected")
            stress=linprog(np.r_[np.zeros(2*n),1],A_ub=lp_matrix,b_ub=-h[aidx,selected],
                           bounds=[*zip(lo.ravel(),hi.ravel()),(0,None)],method="highs",
                           options={"threads":1})
        if stress.x is not None:
            importance=-stress.ineqlin.marginals
    can.sort(key=lambda t:(-importance[t],value[t,options[t][0]]-value[t,options[t][1]],
                           -maxproj[t,options[t][1]]))
    active=set(can[:number])
    r=[]; c=[]; data=[]; lower=[]; upper=[]
    binaries=[]
    def add(cols,vals,l=-np.inf,u=np.inf):
        r.extend([len(lower)]*len(cols)); c.extend(cols);data.extend(vals)
        lower.append(l);upper.append(u)
    for k,(ti,tj) in enumerate(zip(i,j)):
        indices=[2*ti,2*ti+1,2*tj,2*tj+1]
        if k not in active:
            s=selected[k]
            u=norms[k,s]
            add(indices,[*u,*(-u)],l=h[k,s])
        else:
            local=[]
            for s in options[k]:
                var=2*n+len(binaries)
                binaries.append(var)
                local.append(var)
                u=norms[k,s]
                big=max(0.,h[k,s]-minproj[k,s])
                add(indices+[var],[*u,*(-u),-big],l=h[k,s]-big)
            add(local,[1]*len(local),l=1,u=1)
    mat=coo_matrix((data,(r,c)),shape=(len(lower),2*n+len(binaries))).tocsc()
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore",message="Unrecognized options detected")
        result=milp(np.zeros(2*n+len(binaries)),
                    integrality=np.r_[np.zeros(2*n),np.ones(len(binaries))],
                    bounds=Bounds(np.r_[lo.ravel(),np.zeros(len(binaries))],
                                  np.r_[hi.ravel(),np.ones(len(binaries))]),
                    constraints=LinearConstraint(mat,lower,upper),
                    options={"time_limit":seconds,"threads":1})
    sol=None if result.x is None else np.c_[result.x[:2*n].reshape(-1,2),p[:,2]]
    return int(result.status),sol,len(active),len(can)

def source(baseline,anchor,side=15.99975):
    p=load(baseline)
    r=anchor
    t=r["params"]
    n,m=r["pair"]
    a,b,mirror,dx,dy=t
    s=15.9997
    p1=center(rotate(p[n],a),s,shift=(-dx/2,-dy/2))
    p2=center(rotate(p[m],b),s,shift=(dx/2,dy/2),reflect=mirror)
    p1=p1[valid_box(p1,s,0.)]
    p2=p2[valid_box(p2,s,0.)]
    code,x=select(p1,p2,242,r["slack"],3.)
    if x is None:
        return None
    fit,_,_=relax(center(x,side),side,1400,.30,.23)
    return fit

def run(item):
    p,key,L,budget,active,pressure,output=item
    q=center(p,L)
    status,fit,changed,eligible=matrix(q,L,budget,active,2.,pressure)
    line={"source":key,"side":L,"trust":budget,"max_active":active,"active":changed,"eligible":eligible,"pressure":pressure,"status":status}
    if fit is not None:
        line["v20"]=checks(fit)
        if all(c["side"] is not None and float(c["side"])<16 for c in line["v20"].values()):
            dst=output.parent/f"offer_{key}_{L}_{budget}_{active}_{pressure}.csv"
            with dst.open("w",newline="") as stream:
                writer=csv.writer(stream)
                writer.writerow(("id","n","square_id","x","y","angle"))
                n=len(fit)
                for i,q in enumerate(fit):
                    writer.writerow([n*(n-1)//2+i,n,i,*[format(u,".16g") for u in q]])
            line["offer"]=dst.name
    return line

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("baseline",type=Path)
    parser.add_argument("anchors",type=Path)
    parser.add_argument("out",type=Path)
    parser.add_argument("--pressure",action="store_true")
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
    jobs=[(p,i,L,b,k,args.pressure,args.out) for (i,p),L,b,k in product(enumerate(selected),(15.99975,15.99999),(.20,.43,.70),(0,12,30))]
    with ProcessPoolExecutor(5) as pool, args.out.open("w") as stream:
        for record in pool.map(run,jobs):
            print(json.dumps(record),file=stream,flush=True)

if __name__=="__main__":
    main()
