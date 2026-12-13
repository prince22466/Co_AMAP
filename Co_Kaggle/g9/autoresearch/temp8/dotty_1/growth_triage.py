"""Measure how much of an extra square fits in each frozen S13 donor.

Vary the extra square's side, not donor scale. This probes where to start
cooperative growth; finite bearings and frozen donors are not global bounds.
From g9: python -m autoresearch.temp8.dotty_1.growth_triage submissions/submission_13.csv growth_triage.json
"""
import argparse
import hashlib
import json
import math
from pathlib import Path
import numpy as np
from autoresearch.common.geometry import groups,grid_side
from .insert_configuration import Overlay,rectangles,fixed_vertices,PAD,controls
from .portfolio_spread import PIN,FRONTIER_NUMERIC
from .frontier_budget import lift

def center(overlay,hov,L,angle,scale):
    lo,hi=hov.min(axis=(0,1)),hov.max(axis=(0,1))
    if float(max(hi-lo))>L: return None
    hw=(abs(math.cos(angle))+abs(math.sin(angle)))*(scale+PAD)/2
    low,high=hi-L+hw+PAD,lo+L-hw-PAD
    if np.any(low>=high): return None
    edge=hov[:,2]-hov[:,0]
    ang=np.arctan2(edge[:,1],edge[:,0])
    turns=(np.pi/2)*np.arange(4)
    a=np.remainder(np.column_stack((ang[:,None]+turns,
                       np.broadcast_to(angle+turns,(len(ang),4)))),2*np.pi)
    lens=np.array([1.]*4+[scale+PAD]*4)
    e=np.stack((np.cos(a)*lens,np.sin(a)*lens),axis=-1)
    order=np.argsort(a,axis=1,kind="stable")
    ring=np.take_along_axis(e,order[...,None],axis=1).cumsum(axis=1)
    ring=ring-ring.mean(axis=1,keepdims=True)+hov.mean(axis=1,keepdims=True)
    return overlay.find(ring,rectangles(low,high))

def independent_slack(donor,point,angle,scale,L):
    delta=np.asarray(point)-donor[:,:2]
    offs=donor[:,2]-angle
    support=np.abs(np.cos(offs))+np.abs(np.sin(offs))
    a=np.stack((donor[:,2],donor[:,2]+np.pi/2),axis=-1)
    proj=abs(delta[:,0,None]*np.cos(a)+delta[:,1,None]*np.sin(a))
    b=np.array([angle,angle+np.pi/2])
    proj2=abs(delta[:,0,None]*np.cos(b)+delta[:,1,None]*np.sin(b))
    gaps=np.maximum(np.max(proj,axis=1)-.5-.5*scale*support,
                    np.max(proj2,axis=1)-.5*scale-.5*support)
    hw=(abs(math.cos(angle))+abs(math.sin(angle)))*scale/2
    hov=fixed_vertices(donor)
    span=np.max(np.maximum(hov.max(axis=(0,1)),np.asarray(point)+hw)
                -np.minimum(hov.min(axis=(0,1)),np.asarray(point)-hw))
    return float(min(gaps.min(),L-span))

def range_probe(over,hov,L,angle):
    hi=1.02
    if center(over,hov,L,angle,hi) is not None:
        return hi,None
    lo=0.25
    if center(over,hov,L,angle,lo) is None:
        return 0.,lo
    for _ in range(13):
        m=(lo+hi)/2
        if center(over,hov,L,angle,m) is not None: lo=m
        else: hi=m
    return lo,hi

def main():
    arg=argparse.ArgumentParser(description=__doc__)
    arg.add_argument("baseline",type=Path);arg.add_argument("out",type=Path)
    arg.add_argument("--frontier",type=Path,
        default=Path("autoresearch/temp8/dotty_1/frontier_numeric.json"))
    a=arg.parse_args()
    digest=lambda file:hashlib.sha256(file.read_bytes()).hexdigest()
    assert digest(a.baseline)==PIN and digest(a.frontier)==FRONTIER_NUMERIC
    by={n:np.array(r,float) for n,r in groups(a.baseline)}
    bounds={int(n):(float(u),float(l)) for n,u,l in json.loads(a.frontier.read_text())["numeric_bounds"]}
    base={n:grid_side(n) for n in range(1,1001)}
    for n,r in by.items():
        base[n]=min(base[n],float(np.ptp(fixed_vertices(r),axis=(0,1)).max()))
    over=Overlay()
    rows=[]
    try:
        # Fixed donors make the solver useful only if it can recover known cavities.
        ctl=controls(over)
        g=np.array([(i,j,0.) for j in range(3) for i in range(3)])
        delcenter=np.delete(g,4,axis=0)
        ctl["removed_center_room"]=range_probe(over,fixed_vertices(delcenter),3.00001,0.)
        assert ctl["removed_center_room"][0]>.9999
        # A slightly perturbed almost-full grid still cannot fit another full tile.
        g[-1,:2]+=.3
        assert center(over,fixed_vertices(g),3.30001,0.,1.) is None
        ctl["extra_full_tile_refused"]=True
        for n in range(6,201):
            if n in by or n-1 not in by or grid_side(n)**2-n<6 or n not in bounds: continue
            L=grid_side(n)-.008
            lo=bounds[n][1]
            if lo>=L or base[n-1]>=L: continue
            hov=fixed_vertices(by[n-1])
            cases=[(angle,*range_probe(over,hov,L,angle)) for angle in np.linspace(0,np.pi/2,16,endpoint=False)]
            idx=int(np.argmax([p[1] for p in cases]))
            angle,room,cap=cases[idx]
            point=center(over,hov,L,angle,room) if room else None
            slack=independent_slack(by[n-1],point,angle,room,L) if point is not None else None
            if slack is not None: assert slack>=-2e-10,(n,slack)
            rows.append(dict(n=n,L=L,donor_side=base[n-1],max_room=room,cap=cap,independent_slack=slack,
                             sampled_angle_deg=math.degrees(angle),insert_center=point,
                             hypothetical_lift=math.fsum(lift(base,n,L).values()),ranges=cases))
    finally: over.close()
    d=dict(baseline_sha256=PIN,frontier_numeric_sha256=FRONTIER_NUMERIC,controls=ctl,angles=16,target_count=len(rows),
           result="fixed donors and sampled bearings only; no score claim",
           entries=sorted(rows,key=lambda r:-r["max_room"]))
    a.out.write_text(json.dumps(d,indent=2)+"\n")
    for r in d["entries"][:10]: print(r["n"],r["L"],r["max_room"],r["hypothetical_lift"])
if __name__=="__main__":
    main()
