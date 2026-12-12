"""Independent delete/compact/reseat contrast with no third-party poses."""
import argparse
import csv
from concurrent.futures import ProcessPoolExecutor
from itertools import product
import json
import math
from pathlib import Path
import numpy as np
from scipy.spatial import cKDTree
from closure import load,side
from pilot import center,half,margin
from refit import checks,refit
from relax import relax
from staged import insertion_candidates

def stress(p,L):
    h=half(p[:,2,None])
    wall=np.maximum(h-p[:,:2],p[:,:2]+h-L).max(axis=1)
    i,j=cKDTree(p[:,:2]).query_pairs(math.sqrt(2),output_type="ndarray").T
    gaps=margin(p[i],p[j])
    dep=np.maximum(0.,-gaps)
    return np.bincount(np.r_[i,j],weights=np.r_[dep,dep],minlength=len(p))+np.maximum(0.,wall)

def trial(job):
    q,inc,L,key,idx,compact,out=job
    n=len(q)
    base=np.delete(q,idx,axis=0)
    if compact:
        base,o,w=relax(center(base,L),L,950,.28,.25)
    else:
        o,w=None,None
    rng=np.random.default_rng(key+149)
    pts,gap=insertion_candidates(base,np.ones(len(base)),L,1.,rng,
                                 [0.,-.16,.16,np.pi/4,-.31,.31,float(q[idx,2])])
    # Select best distant hole, not the ejected pose or its immediate
    # neighborhood. Match this rule in both arms of the contrast.
    sep=np.linalg.norm(pts[:,:2]-q[idx,:2],axis=1)
    choices=np.flatnonzero(sep>.52)
    i=choices[np.argmax(gap[choices])]
    seed=np.r_[base,pts[i:i+1]]
    fit,ov,wall=relax(center(seed,L),L,1300,.31,.25)
    c=refit(center(fit,inc),inc-2e-8,.16)
    row={"n":n,"key":key,"tile":idx,"target":L,"mode":"squeeze" if compact else "direct",
         "source_side":inc,"pre_insert_residual":None if o is None else max(o,w),
         "insert_clearance":float(gap[i]),"overlap":ov,"wall":wall,
         "lp_side":None if c is None else c[0]}
    if c is not None:
        row["v20"]=checks(c[1])
        if all(r["side"] is not None and float(r["side"])<inc for r in row["v20"].values()):
            dest=out/f"offer_{n}_{key}_{compact}.csv"
            with dest.open("w",newline="") as stream:
                writer=csv.writer(stream)
                writer.writerow(("id","n","square_id","x","y","angle"))
                for i,p in enumerate(c[1]):
                    writer.writerow([n*(n-1)//2+i,n,i,*[format(u,".16g") for u in p]])
            row["offer"]=dest.name
    return row

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("baseline",type=Path)
    parser.add_argument("out",type=Path)
    args=parser.parse_args()
    args.out.mkdir()
    d=load(args.baseline)
    jobs=[]
    for n in (155,232,295,456):
        inc=side(d[n]);L=inc-.0005
        raw=center(d[n],L)
        p,_,_=relax(raw,L,1000,.22)
        danger=stress(p,L)
        stress_ids=np.argsort(danger)[::-1]
        chosen=[]
        for i in stress_ids:
            if all(np.linalg.norm(p[i,:2]-p[j,:2])>1.7 for j in chosen):
                chosen.append(int(i))
            if len(chosen)==6:break
        jobs.extend((p,inc,L,k,i,c,args.out) for (k,i),c in product(enumerate(chosen),(False,True)))
    with ProcessPoolExecutor(5) as pool, (args.out/"trials.jsonl").open("w") as stream:
        for record in pool.map(trial,jobs):
            print(json.dumps(record),file=stream,flush=True)

if __name__=="__main__":
    main()
