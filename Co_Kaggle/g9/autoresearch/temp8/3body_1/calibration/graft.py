"""Generate new historical seed topologies using opposed donor pieces."""
import argparse
import hashlib
import csv
from concurrent.futures import ProcessPoolExecutor
from itertools import product
import json
import math
from pathlib import Path
import numpy as np
from scipy.spatial import cKDTree
from closure import load,side
from mobile import rotate,selection
from pilot import center,half,margin,valid_box
from polish_mobile import trim
from refit import checks,refit
from relax import relax

def violation(p,L):
    h=half(p[:,2,None])
    wall=max(float((h-p[:,:2]).max()),float((p[:,:2]+h-L).max()),0.)
    i,j=cKDTree(p[:,:2]).query_pairs(math.sqrt(2),output_type="ndarray").T
    e=np.maximum(0,-margin(p[i],p[j]))
    return float((e@e)+len(p)*wall*wall)

def seed_search(src,t,L):
    # Keep only independent grafts with substantive support from each donor,
    # and keep the least strained candidate of each distinct split type.
    best={}
    tests=0
    for (i,p),(j,q) in product(src,src):
        if i==j:continue
        for direction,delta,reflect,axis,theta in product((0,1),(-.28,0.,.28),(0,1,2,4),
                                                     (0.,np.pi/4,np.pi/2),(-.032,0.,.032)):
            v=np.array([np.cos(axis),np.sin(axis)])
            a=center(rotate(p,theta),L,shift=delta*v)
            b=center(rotate(q,-theta),L,shift=-delta*v,reflect=reflect)
            side_a=(a[:,:2]-L/2)@v
            side_b=(b[:,:2]-L/2)@v
            if direction:
                side_a,side_b=-side_a,-side_b
            a=a[(side_a>=-1.15)&valid_box(a,L,.16)]
            b=b[(side_b<=1.15)&valid_box(b,L,.16)]
            if not len(a) or not len(b):continue
            f,k=selection(a,b,.055)
            tests+=1
            if len(f)<t or min(k,len(f)-k)<max(3,t//8):continue
            f=trim(f,t,np.random.default_rng(77))
            v=violation(f,L)
            cat=(i,j,direction,axis)
            if cat not in best or v<best[cat][0]:
                best[cat]=(v,(i,j,direction,delta,reflect,axis,theta),f)
    return tests,sorted(best.values(),key=lambda x:x[0])[:12]

def trial(job):
    n,old,held,mode,params,p,optim,out=job
    q=p
    history=[]
    for L in (old+.004,old*.4+held*.6,held+.00002):
        q,o,w=relax(center(q,L),L,950,.27,.25)
        history.append(max(o,w))
    r=refit(center(q,old),old-2e-8,.16)
    row={"n":n,"mode":mode,"params":params,"rank_cost":optim,"history":history,
         "lp_side":None if r is None else r[0]}
    if r is not None:
        proof=checks(r[1])
        row["v20"]=proof
        if all(c["side"] is not None for c in proof.values()):
            L=max(float(c["side"]) for c in proof.values())
            row["fraction"]=(old-L)/(old-held)
            if L<held-2e-7:
                tag=hashlib.sha256(repr(params).encode()).hexdigest()[:10]
                dst=out/f"novel_{n}_{mode}_{tag}.csv"
                with dst.open("w",newline="") as stream:
                    writer=csv.writer(stream)
                    writer.writerow(("id","n","square_id","x","y","angle"))
                    for i,p in enumerate(r[1]):
                        writer.writerow([n*(n-1)//2+i,n,i,*[format(u,".16g") for u in p]])
                row["offer"]=dst.name
    return row

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive",type=Path)
    parser.add_argument("benchmark",type=Path)
    parser.add_argument("out",type=Path)
    args=parser.parse_args()
    args.out.mkdir()
    d=load(args.archive)
    hist=json.loads(args.benchmark.read_text())
    refs=hist["calibration_final_s3"]["cases"]
    jobs=[]
    tests={}
    for n in (28,106):
        rec=next(r for r in refs if r["n"]==n)
        old,held=rec["old"],rec["held_out"]
        src=[(i,d[i]) for i in range(n-4,n+5) if i in d and side(d[i])<old+.4]
        checks_,seeds=seed_search(src,n,old)
        tests[n]={"matches":checks_,"retained":len(seeds),"donors":[i for i,q in src]}
        jobs.append((n,old,held,"direct",[n],d[n],None,args.out))
        jobs.extend((n,old,held,"graft",s,p,v,args.out) for v,s,p in seeds)
    with ProcessPoolExecutor(5) as pool:
        report=list(pool.map(trial,jobs))
    (args.out/"receipt.json").write_text(json.dumps({"tests":tests,"results":report},indent=2)+"\n")

if __name__=="__main__":
    main()
