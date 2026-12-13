"""Install a staggered, bent fault into two half-grid starts for n=115."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from autoresearch.common.geometry import save_candidates
from .vacancy_relax import control,check,optimize,repair_fixed_axis

N=115
L=10.992

def start(trial,arm):
    rng=np.random.default_rng(907149+trial)
    sites=np.array([(i,j) for j in range(11) for i in range(11)],dtype=float)
    x,y=sites.T
    # Intentionally bend the fault left, through the middle, then right.
    curve=5.+1.45*np.tanh((y-5)/1.8)
    d=x-curve
    order=np.argsort(abs(d)+.5*rng.random(len(d)),kind="stable")
    holes=order[:6]
    sites=np.delete(sites,holes,axis=0)
    d,y=np.delete(d,holes),sites[:,1]
    polarity=1 if trial%2 else -1
    amp=(.10,.19,.28)[trial%3]
    noise=rng.normal(0,[.013,.013,.018],(N,3))
    x=sites[:,0]
    if arm=="locked":
        base=np.column_stack(([.5]*N,[.5]*N,[0.]*N))+np.column_stack((x,y,np.zeros(N)))*(L-1)/10.
        return base+noise
    s=np.tanh(d)
    f=np.exp(-np.abs(d)/2.)
    # Opposite longitudinal shifts on either side leave a movable zipper,
    # whose local rotation changes sign across the central elbow.
    delta=np.column_stack((-.55*amp*f,polarity*2.35*amp*s,
                           polarity*amp*f*np.tanh((y-5)/1.5)))
    base=np.column_stack((.5+x*(L-1)/10,.5+y*(L-1)/10,np.zeros(N)))
    return base+delta+noise

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("baseline",type=Path)
    parser.add_argument("out",type=Path)
    args=parser.parse_args()
    args.out.mkdir(parents=True,exist_ok=True)
    records,offers=[],{}
    ctl=control(args.baseline,np.random.default_rng(885))
    for t in range(10):
        for arm in ("bent","locked"):
            p=start(t,arm)
            path=[]
            for e in (11.025,11.0,L):
                if path:
                    p[:,:2]-=.5*(path[-1]["box"]-e)
                else:
                    p[:,:2]+=.5*(e-L)
                p,nit,(loss,peak)=optimize(p,e,1000)
                path.append(dict(box=e,loss=loss,peak=peak,nit=nit))
            q,lp=repair_fixed_axis(p)
            row=dict(trial=t,arm=arm,path=path,lp=lp)
            if lp is not None and lp<11-1e-7:
                rows,exact=check(q)
                row["exact"]=exact
                if rows is not None and exact<11-1e-7 and (N not in offers or exact<offers[N][0]):
                    offers[N]=(exact,rows)
            records.append(row)
            print(t,arm,path[-1]["loss"],lp,flush=True)
    save_candidates(args.out/"offers.csv",{n:o[1] for n,o in offers.items()})
    payload=dict(baseline_sha256=hashlib.sha256(args.baseline.read_bytes()).hexdigest(),
                 controls=ctl,n=N,target=L,records=records,offers={n:o[0] for n,o in offers.items()})
    (args.out/"receipt.json").write_text(json.dumps(payload,separators=(",",":"))+"\n")

if __name__=="__main__":
    main()
