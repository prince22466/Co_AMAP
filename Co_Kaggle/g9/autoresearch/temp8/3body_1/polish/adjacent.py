"""Grow and shrink adjacent S13 counts with full-size geometry."""
import argparse
import csv
from concurrent.futures import ProcessPoolExecutor
from itertools import product
import json
from pathlib import Path
import numpy as np
from closure import load,side
from pilot import center,half
from refit import checks,refit
from relax import relax
from staged import insertion_candidates

def starts(p,n,L):
    q=center(p,L)
    if len(q)<n:
        v,gap=insertion_candidates(q,np.ones(len(q)),L,1.,np.random.default_rng(479),
                                   [0.,-.16,.16,np.pi/4,.31,-.31])
        chosen=[]
        for i in np.argsort(gap)[::-1]:
            if not np.isfinite(gap[i]):continue
            if all(np.linalg.norm(v[i,:2]-v[j,:2])>1.3 for j in chosen):
                chosen.append(i)
            if len(chosen)>=6:break
        return [(int(i),float(gap[i]),np.r_[q,v[i:i+1]]) for i in chosen]
    h=half(q[:,2])
    corners=np.stack([q[:,0]-h,L-q[:,0]-h,q[:,1]-h,L-q[:,1]-h],axis=1)
    ids=np.unique(np.r_[corners.argmin(axis=0),corners.sum(axis=1).argmin(),np.argmin(abs(q[:,2]-.5))])
    return [(int(i),float(corners[i].min()),np.delete(q,i,axis=0)) for i in ids]

def run(item):
    n,source,key,gap,p,inc,L,passes,out=item
    q=p
    history=[]
    for j in range(passes):
        side_goal=inc+.012 if j==0 else L
        q,o,w=relax(center(q,side_goal),side_goal,950,.27,.25)
        history.append(dict(side=side_goal,overlap=o,wall=w))
        r=refit(center(q,inc),inc-2e-8,.19)
        if r is not None:
            v=checks(r[1])
            if all(c["side"] is not None and float(c["side"])<inc for c in v.values()):
                filename=f"offer_{n}_{source}_{key}.csv"
                with (out/filename).open("w",newline="") as stream:
                    writer=csv.writer(stream)
                    writer.writerow(("id","n","square_id","x","y","angle"))
                    for i,p in enumerate(r[1]):
                        writer.writerow([n*(n-1)//2+i,n,i,*[format(u,".16g") for u in p]])
                return dict(n=n,source=source,idx=key,start_gap=gap,history=history,
                            incumbent=inc,offer=filename,v20=v)
    return dict(n=n,source=source,idx=key,start_gap=gap,history=history,incumbent=inc)

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("baseline",type=Path)
    parser.add_argument("out",type=Path)
    parser.add_argument("--passes",type=int,default=3)
    args=parser.parse_args()
    args.out.mkdir()
    d=load(args.baseline)
    jobs=[]
    for n in (155,199,232,295,303,332,414,456):
        inc=side(d[n]);L=inc-.0008
        for sign in (-1,1):
            s=n+sign
            if s not in d:continue
            for key,score,p in starts(d[s],n,inc+.012):
                jobs.append((n,s,key,score,p,inc,L,args.passes,args.out))
    with ProcessPoolExecutor(5) as pool, (args.out/"trials.jsonl").open("w") as stream:
        for record in pool.map(run,jobs):
            print(json.dumps(record),file=stream,flush=True)

if __name__=="__main__":
    main()
