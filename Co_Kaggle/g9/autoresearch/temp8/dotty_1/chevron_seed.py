"""Coherent chevron start for 138 squares, with matched early-angle release."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from scipy.optimize import minimize
from autoresearch.common.geometry import save_candidates
from .vacancy_relax import check, control, optimize, repair_fixed_axis, residual

TARGET=11.990
N=138
PATH=(12.02,12.004,11.998,TARGET)

def start(trial):
    rng=np.random.default_rng(942175+trial)
    sites=np.array([(i,j) for j in range(12) for i in range(12)],dtype=float)
    x,y=sites.T
    pivot=5.5+(.7 if trial%2 else -.7)
    amp=(.06,.105,.15,.19)[trial%4]
    # Two local rows meet at a movable apex. Adjacent chevrons may
    # alternate shoulders, instead of sharing one bearing across the box.
    cross=(x-pivot)
    if trial%3==0:
        pattern=np.ones(len(x))
    elif trial%3==1:
        pattern=np.where(y%2==0,1.,-1.)
    else:
        pattern=np.where((y//2)%2==0,1.,-1.)
    angle=amp*np.sign(cross)*pattern
    offset=(np.cos(angle)-1.)*cross
    rise=np.sin(angle)*cross
    weight=np.exp(-abs(cross)*.85)+.03
    holes=rng.choice(len(x),6,replace=False,p=weight/weight.sum())
    coords=np.delete(np.column_stack((x+offset,y+rise,angle)),holes,axis=0)
    coords[:,:2]-=coords[:,:2].mean(axis=0)
    coords[:,:2]*=(PATH[0]-1.)/11
    coords[:,:2]+=PATH[0]/2
    coords+=rng.normal(0,[.007,.007,.01],coords.shape)
    return coords,amp

def constrained(q,L,angles,strength,steps):
    keep=np.argsort(abs(angles))[-(len(angles)//3):]
    width=np.full(len(q),np.inf)
    width[keep]=strength
    low=angles-width
    high=angles+width
    bounds=[b for low,high in zip(low,high) for b in
            ((None,None),(None,None),(float(low),float(high)))]
    def f(z):
        loss,g,_=residual(z,L)
        return loss,g
    p=minimize(f,q.ravel(),jac=True,method="L-BFGS-B",bounds=bounds,
               options=dict(maxiter=steps,ftol=1e-18,gtol=1e-10,maxls=40))
    loss,_,peak=residual(p.x,L)
    return p.x.reshape(-1,3),p.nit,(loss,peak)

def trial(p,amp,arm):
    stages=[]
    q=p.copy()
    for j,L in enumerate(PATH):
        if j:
            q[:,:2]-=(PATH[j-1]-L)/2
        if arm=="hold_then_release" and j<2:
            q,it,(loss,peak)=constrained(q,L,p[:,2],amp*(.35 if j==0 else .7),700)
        else:
            q,it,(loss,peak)=optimize(q,L,700)
        stages.append(dict(L=L,loss=loss,peak=peak,nit=it,tilt_rms=float(np.mean(q[:,2]**2)**.5)))
    q,lp=repair_fixed_axis(q)
    return q,lp,stages

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("baseline",type=Path)
    parser.add_argument("out",type=Path)
    parser.add_argument("--trials",type=int,default=10)
    args=parser.parse_args()
    args.out.mkdir(parents=True,exist_ok=True)
    records,offers=[],{}
    ctl=control(args.baseline,np.random.default_rng(885))
    for t in range(args.trials):
        p,amp=start(t)
        for arm in ("hold_then_release","immediate_release"):
            q,lp,stages=trial(p,amp,arm)
            row=dict(trial=t,arm=arm,amp=amp,stages=stages,lp=lp)
            if lp is not None and lp<12-1e-7:
                rows,side=check(q)
                row["exact"]=side
                if rows is not None and side<12-1e-7 and (N not in offers or side<offers[N][0]):
                    offers[N]=(side,rows)
            records.append(row)
            print(t,arm,stages[-1]["loss"],lp,flush=True)
    save_candidates(args.out/"offers.csv",{n:o[1] for n,o in offers.items()})
    payload=dict(baseline_sha256=hashlib.sha256(args.baseline.read_bytes()).hexdigest(),
                 controls=ctl,n=N,target=TARGET,records=records,offers={n:o[0] for n,o in offers.items()})
    (args.out/"receipt.json").write_text(json.dumps(payload,separators=(",",":"))+"\n")

if __name__=="__main__":
    main()
