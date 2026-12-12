"""Recombine independent wall strips with the sliding-row lattice."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from itertools import product
import json
from pathlib import Path
import numpy as np
from mobile import selection
from pilot import center,half,valid_box
from refit import checks,refit
from sliding import sliding_lattice

def patch(side,width,angle,phase,wall,reach=1.):
    # Build a separate rotated grid inside a small rectangle touching a
    # container wall. The two interior border segments remain free seams.
    length=side*reach
    span=int(max(length,width))+2
    ij=np.array(list(product(range(-span,span+1),repeat=2)),float)
    c,s=np.cos(angle),np.sin(angle)
    xy=(ij+phase)@np.array([[c,s],[-s,c]])+[side/2,width/2]
    h=half(angle)+2e-8
    take=(np.abs(xy[:,0]-side/2)+h<=length/2)&(xy[:,1]>=h)&(xy[:,1]+h<=width)
    xy=xy[take]
    # Map the same bottom-wall generator to the four walls.
    for _ in range(wall):
        xy=np.c_[side-xy[:,1],xy[:,0]]
    return np.c_[xy,np.full(len(xy),angle+np.pi/2*wall)]

def trial(job):
    side,phi,rowphase,edge,slack=job
    base=sliding_lattice(side,phi,rowphase,edge)
    best=(len(base),0)
    result=base
    top=None
    steps=0
    for angle,width,phase,reach in product((0.,-.11,.11,-.28,.28,np.pi/4),(1.2,2.2,3.2,4.2),
                                         ((0.,0.),(.25,.25),(.5,.5),(.75,.75)),(.70,1.)):
        # Rotating the symmetric core is equivalent to changing which wall
        # contributes to the single patch. Two inequivalent adjacent walls
        # are included to cover the asymmetric row alignment.
        for wall in (0,1):
            p=patch(side,width,angle,phase,wall,reach)
            if not len(p):
                continue
            q,k=selection(base,p,slack)
            rank=(len(q),min(k,len(q)-k))
            steps+=1
            if rank>best:
                best=rank; result=q
                top=(angle,width,phase,reach,wall)
    return dict(side=side,angle=phi,row_phase=rowphase,edge=edge,slack=slack,
                base_count=len(base),tested=steps,best_count=best[0],
                minority_count=best[1],patch=top),result

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out",type=Path)
    args=parser.parse_args()
    args.out.mkdir()
    specs=list(product((15.9997,17.9847),(.108,.118,.126,.133,.145,.16),(0.,.0625,.5),
                       (.0,.5,1.),(0.,.03)))
    with ProcessPoolExecutor(5) as pool, (args.out/"trials.jsonl").open("w") as stream:
        for i,(r,p) in enumerate(pool.map(trial,specs)):
            base_target=242 if r["side"]<16 else 308
            if len(p)>=base_target:
                dest=args.out/f"seed_{i:03}.npy"
                np.save(dest,p)
                r["seed"]=dest.name
                if r["slack"]==0:
                    cert=refit(center(p,r["side"]),r["side"],.06)
                    v=checks(p if cert is None else cert[1])
                    r["v20"]=v
                    if all(c["side"] is not None and float(c["side"])<r["side"] for c in v.values()):
                        r["verified_below_box"]=True
            print(json.dumps(r),file=stream,flush=True)

if __name__=="__main__":
    main()
