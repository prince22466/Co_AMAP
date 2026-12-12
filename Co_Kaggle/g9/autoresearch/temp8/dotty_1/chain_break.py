"""Matched nonlocal site kicks guided by certified chains."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from autoresearch.common.geometry import save_candidates
from .chain_certificate import chains,diagnostic
from .chevron_seed import start,PATH,TARGET
from .vacancy_relax import check,optimize,repair_fixed_axis

def hit_sites(lines,n,rng):
    open_set=list(range(len(lines)))
    chosen=[]
    while open_set:
        freq=np.zeros(n)
        for k in open_set:
            freq[lines[k][0]]+=1
        sites=np.flatnonzero(freq==freq.max())
        idx=int(rng.choice(sites))
        chosen.append(idx)
        open_set=[k for k in open_set if idx not in lines[k][0]]
    return np.array(chosen,dtype=int)

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("baseline",type=Path)
    parser.add_argument("out",type=Path)
    args=parser.parse_args()
    args.out.mkdir(parents=True,exist_ok=True)
    records,offers=[],{}
    for t in (0,1,2,5,8,9):
        p,_=start(t)
        for j,L in enumerate(PATH):
            if j:
                p[:,:2]-=.5*(PATH[j-1]-L)
            p,_,_=optimize(p,L,700)
        full=chains(p,12,TARGET)
        for s in range(2):
            rng=np.random.default_rng(4118+10*t+s)
            chosen=hit_sites(full,len(p),rng)
            uniform=rng.choice(len(p),len(chosen),replace=False)
            direction=rng.choice([-1.,1.],size=(len(chosen),3))
            displacement=direction*np.array([.11,.11,.21])
            for arm,sites in (("hit",chosen),("random",uniform)):
                q=p.copy()
                q[sites]+=displacement
                hit=sum(bool(np.intersect1d(ids,sites).size) for ids,_ in full)
                q,nit,(loss,peak)=optimize(q,TARGET,1200)
                certified,axis=diagnostic(q,12,TARGET,.01,.01)
                q,lp=repair_fixed_axis(q)
                row=dict(trial=t,restart=s,arm=arm,picked=len(sites),covered=hit,initial_chains=len(full),
                         nit=nit,loss=loss,peak=peak,local_bound_after_refit=certified,lp=lp)
                if lp is not None and lp<12-1e-7:
                    rows,side=check(q)
                    row["candidate"]=side
                    if rows is not None and side<12-1e-7 and (138 not in offers or side<offers[138][0]):
                        offers[138]=(side,rows)
                records.append(row)
                print(row,flush=True)
    save_candidates(args.out/"offers.csv",{n:o[1] for n,o in offers.items()})
    payload=dict(baseline_sha256=hashlib.sha256(args.baseline.read_bytes()).hexdigest(),
                 target=TARGET,records=records,offers={n:o[0] for n,o in offers.items()})
    (args.out/"receipt.json").write_text(json.dumps(payload,separators=(",",":"))+"\n")

if __name__=="__main__":
    main()
