"""Generate pose-free layouts through centroidal cells and local bearing order."""
import argparse
import hashlib
import json
import math
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree
from scipy.stats import qmc
from autoresearch.common.geometry import save_candidates
from .vacancy_relax import check, optimize, repair_fixed_axis, repair_uniform

L0=12.52
BOXES=(L0,12.27,12.08,11.99)
N=138

def sample_centres(n,L,seed):
    # No tiled start and no poses from the archive.
    s=qmc.LatinHypercube(2,seed=seed).random(n)
    return .56+(L-1.12)*s

def cvt(p,L,seed,metric,iterations=40):
    query=.53+(L-1.06)*qmc.Sobol(2,scramble=True,seed=124991+seed).random_base2(15)
    p=p.copy()
    for _ in range(iterations):
        owner=cKDTree(p).query(query,p=metric)[1]
        mass=np.bincount(owner,minlength=len(p))
        ok=mass>0
        move=np.column_stack([np.bincount(owner,weights=query[:,i],minlength=len(p)) for i in range(2)])
        p[ok]=.25*p[ok]+.75*move[ok]/mass[ok,None]
    return p

def bearings(p):
    d,j=cKDTree(p).query(p,k=5)
    dif=p[j[:,1:]]-p[:,None,:]
    th=np.arctan2(dif[...,1],dif[...,0])
    weight=1/np.maximum(d[:,1:],.04)**2.5
    order=np.sum(weight*np.exp(4j*th),axis=1)
    values=np.angle(order)/4
    # Snap to the wall's orientation near the walls rather than aligning
    # to an interior neighbor across the boundary.
    border=np.minimum(p,L0-p).min(axis=1)
    return values*np.clip((border-.52)/.65,0.,1.)

def run(p,a, steps):
    q=np.column_stack((p,a))
    stages=[]
    for j,L in enumerate(BOXES):
        if j:
            q[:,:2]*=L/BOXES[j-1]
        q,nit,(loss,peak)=optimize(q,L,steps)
        stages.append(dict(L=L,nit=nit,loss=loss,peak=peak))
    qp,lp=repair_fixed_axis(q)
    if lp is None:
        qp,lp=repair_uniform(q)
    return qp,lp,stages

def control():
    # Analytic sub-grid pinwheel: corner square support 1/sqrt(2),
    # center diamond support .5 along its own diagonal axes.
    L=2+1/math.sqrt(2)+1e-6
    p=np.array([(x,y,0.) for x in (.5,L-.5) for y in (.5,L-.5)]+[(L/2,L/2,math.pi/4)])
    _,side=check(p)
    assert side is not None and side<2.707108
    # An already centered two-site symmetric partition should stay centered
    # (Sobol quadrature error is bounded here by explicit test tolerance).
    q=np.array([[1.015,1.5],[1.985,1.5]])
    for m in (2,12):
        r=cvt(q,3.,0,m,4)
        assert np.max(abs(r-q))<.003
    return dict(pinned_v20_analytic_side=side,centroid_sanity=True)

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("baseline",type=Path)
    parser.add_argument("out",type=Path)
    parser.add_argument("--trials",type=int,default=5)
    parser.add_argument("--steps",type=int,default=750)
    args=parser.parse_args()
    args.out.mkdir(parents=True,exist_ok=True)
    records,offers=[],{}
    ctl=control()
    print(ctl,flush=True)
    for t in range(args.trials):
        raw=sample_centres(N,L0,52043+t)
        for metric in ("raw","euclidean","p12"):
            p=cvt(raw,L0,t,2. if metric=="euclidean" else 12.) if metric!="raw" else raw
            a=bearings(p)
            arms=("local_bearing","axis") if metric!="raw" else ("local_bearing",)
            for phase in arms:
                q,lp,stages=run(p,a if phase=="local_bearing" else np.zeros(N),args.steps)
                row=dict(trial=t,center_family=metric,angle_family=phase,side_estimate=lp,stages=stages)
                if lp is not None and lp<12-1e-7:
                    rows,side=check(q)
                    row["candidate"]=side
                    if rows is not None and side<12-1e-7 and (N not in offers or side<offers[N][0]):
                        offers[N]=(side,rows)
                records.append(row)
                print(t,metric,phase,stages[-1]["loss"],lp,flush=True)
    save_candidates(args.out/"offers.csv",{n:o[1] for n,o in offers.items()})
    payload=dict(baseline_sha256=hashlib.sha256(args.baseline.read_bytes()).hexdigest(),
                 controls=ctl,n=N,target=BOXES[-1],steps=args.steps,records=records,
                 offers={n:o[0] for n,o in offers.items()})
    (args.out/"receipt.json").write_text(json.dumps(payload,separators=(",",":"))+"\n")

if __name__=="__main__":
    main()
