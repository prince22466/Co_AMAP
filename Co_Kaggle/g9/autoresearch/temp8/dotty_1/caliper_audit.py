"""Find the best rigid bearing of each existing layout by convex-hull events."""
import argparse
import hashlib
import json
import math
from pathlib import Path

import numpy as np
from scipy.spatial import ConvexHull

from autoresearch.common.geometry import groups,save_candidates
from autoresearch.common.score_official import verify
from .vacancy_relax import check, repair_uniform

QUARTER=np.pi/2
SIGNS=np.array([[-.5,-.5],[-.5,.5],[.5,.5],[.5,-.5]])

def vertices(p):
    c,s=np.cos(p[:,2]),np.sin(p[:,2])
    u=np.column_stack((c,s))
    v=np.column_stack((-s,c))
    return (p[:,None,:2]+SIGNS[:,0][None,:,None]*u[:,None,:]
            +SIGNS[:,1][None,:,None]*v[:,None,:]).reshape(-1,2)

def fixed_bearing(points, angle):
    u=np.array([np.cos(angle),np.sin(angle)])
    v=np.array([-u[1],u[0]])
    return max(np.ptp(points@u),np.ptp(points@v))

def caliper(points):
    hull=points[ConvexHull(points).vertices]
    edges=np.roll(hull,-1,axis=0)-hull
    normals=np.arctan2(edges[:,1],edges[:,0])+QUARTER
    breaks=np.unique(np.r_[0.,np.remainder(normals,QUARTER),QUARTER])
    mids=(breaks[:-1]+breaks[1:])/2
    projections=hull@np.stack((np.cos(mids),np.sin(mids)))
    perpendicular=hull@np.stack((-np.sin(mids),np.cos(mids)))
    x=hull[projections.argmax(axis=0)]-hull[projections.argmin(axis=0)]
    y=hull[perpendicular.argmax(axis=0)]-hull[perpendicular.argmin(axis=0)]
    # Equation for equal active widths: (x_x-y_y) cos + (x_y+y_x) sin = 0.
    eq=np.mod(np.arctan2(-(x[:,0]-y[:,1]),x[:,1]+y[:,0]),np.pi)
    eq=eq[(breaks[:-1]<=eq)&(eq<=breaks[1:])]
    angles=np.r_[breaks,eq]
    u=np.stack((np.cos(angles),np.sin(angles)))
    v=np.stack((-u[1],u[0]))
    sides=np.maximum(np.ptp(hull@u,axis=0),np.ptp(hull@v,axis=0))
    k=sides.argmin()
    return float(angles[k]),float(sides[k]),len(hull),len(angles)

def turn(p,t):
    c,s=np.cos(t),np.sin(t)
    q=p.copy()
    q[:,:2]=q[:,:2]@np.array([[c,-s],[s,c]])
    q[:,2]-=t
    return q

def control():
    # Rigidly turn a known 3x3 lattice away from optimal. The optimum
    # restores side 3, not just the best angle from an arbitrary sampling grid.
    p=np.array([(i,j,0.) for i in range(3) for j in range(3)])
    p=turn(p,-.234567890123)
    pts=vertices(p)
    before=fixed_bearing(pts,0.)
    t,L,_,_=caliper(pts)
    assert abs(L-3.)<1e-12 and before-L>.5
    q,_=repair_uniform(turn(p,t))
    _,verified=check(q)
    assert verified is not None and 3<=verified<3.000001
    # Width equals height in the interior for this 3x1 rectangle.
    a=np.array([[0.,0.],[3.,0.],[0.,1.],[3.,1.]])
    _,L,_,_=caliper(a)
    assert abs(L-math.sqrt(8))<1e-12
    return {"start_side":before,"verified_side":verified,"rectangle_crossing_side":L}

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("baseline",type=Path)
    parser.add_argument("out",type=Path)
    args=parser.parse_args()
    args.out.mkdir(parents=True,exist_ok=True)
    records,offers=[],{}
    ctl=control()
    for n,r in groups(args.baseline):
        p=np.array(r,dtype=float)
        pts=vertices(p)
        L0=fixed_bearing(pts,0.)
        t,L,hull,events=caliper(pts)
        row=dict(n=n,bbox_before=L0,bbox_min=L,angle=t,hull=hull,events=events)
        if L < L0-1e-7:
            b=verify((n,r))
            if b[2] is not None:
                refined,_=repair_uniform(turn(p,t))
                rows,side=check(refined)
                row.update(verified_base=float(b[2]),verified_candidate=side)
                if side is not None and min(float(b[2]),math.ceil(math.sqrt(n)))-side>1e-7:
                    offers[n]=rows
                    row["score_gain"]=(min(float(b[2]),math.ceil(math.sqrt(n)))-side)/math.sqrt(n)
            print(row,flush=True)
        records.append(row)
    report=dict(baseline_sha256=hashlib.sha256(args.baseline.read_bytes()).hexdigest(),
                control=ctl,groups=len(records),events=sum(r["events"] for r in records),
                largest_predicted_gain=max(r["bbox_before"]-r["bbox_min"] for r in records),
                total_verified_gain=math.fsum(r.get("score_gain",0) for r in records),
                deltas=[r for r in records if r["bbox_before"]-r["bbox_min"]>1e-8])
    print(report,flush=True)
    save_candidates(args.out/"offers.csv",offers)
    (args.out/"receipt.json").write_text(json.dumps(report,indent=2)+"\n")

if __name__=="__main__":
    main()
