"""Generate a clipped diagonal seam plus two independently phased outer regions."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from itertools import product
import json
from pathlib import Path
import numpy as np
from mobile import selection
from pilot import center,half,valid_box
from refit import checks,refit
from sliding import PITCH,sliding_lattice

def page(L,phase,sign,cut,theta):
    # Each outer component is an independent lattice clipped to a
    # half-plane. Give the lower and upper regions different phases.
    i=np.arange(-12,13)
    ij=np.array(list(product(i,i)),float)
    c,s=np.cos(theta),np.sin(theta)
    xy=(ij+phase)@np.array([[c,s],[-s,c]])+L/2
    p=np.c_[xy,np.full(len(xy),theta)]
    dot=(p[:,0]-p[:,1])/np.sqrt(2)
    radius=half(theta+np.pi/4)
    return p[valid_box(p,L,0.)&(sign*(dot-cut)>=radius+2e-8)]

def sliding_page(L,phase,edge,sign,cut,theta):
    # Intersect each rotated center line with the square and its assigned
    # half-plane before optimizing row phase. The plane support applies to
    # the whole square, not merely its center.
    c,s=np.cos(theta),np.sin(theta)
    wall=L/2-half(theta)-3e-8
    support=half(theta+np.pi/4)+3e-8
    tiles=[]
    for j in range(-12,13):
        v=(j+phase)*PITCH
        lo,hi=-np.inf,np.inf
        planes=[(c,wall+v*s),(-c,wall-v*s),(s,wall-v*c),(-s,wall+v*c),
                (-sign*(c-s)/np.sqrt(2),-support-sign*cut-sign*(s+c)*v/np.sqrt(2))]
        for u,b in planes:
            if abs(u)<1e-14:
                if b<0:lo,hi=np.inf,-np.inf
            elif u>0:hi=min(hi,b/u)
            else:lo=max(lo,b/u)
        if lo<=hi:
            k=1+int(np.floor((hi-lo)/PITCH))
            u=lo+edge*(hi-lo-(k-1)*PITCH)+PITCH*np.arange(k)
            tiles.extend(zip(u*c-v*s+L/2,u*s+v*c+L/2,np.full(k,theta)))
    p=np.asarray(tiles).reshape(-1,3)
    assert valid_box(p,L,0.).all()
    return p

def bridge(L,centerline,angle,phase,edge):
    q=sliding_lattice(L,angle,phase,edge)
    dot=(q[:,0]-q[:,1])/np.sqrt(2)
    take=abs(dot-centerline)<=2.65
    return q[take]

def trial(item):
    L,cut,outer_angle,seam_angle,outer_offset,bphase,slack,slide=item
    if slide:
        low=sliding_page(L,outer_offset,1.,-1,cut,-outer_angle)
        high=sliding_page(L,outer_offset,.0,1,cut,outer_angle)
    else:
        low=page(L,(outer_offset,.5),-1,cut,-outer_angle)
        high=page(L,(.5,outer_offset),1,cut,outer_angle)
    q=bridge(L,cut,seam_angle,bphase,.5)
    outer=np.r_[low,high]
    new,k=selection(outer,q,slack)
    r=dict(L=L,cut=cut,outer_angle=outer_angle,seam_angle=seam_angle,
           outer_phase=outer_offset,bridge_phase=bphase,slack=slack,sliding_shoulders=slide,
           shoulder_count=len(outer),bridge_count=len(q),count=len(new),bridge_kept=len(new)-k)
    return r,new

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out",type=Path)
    parser.add_argument("--sliding-shoulders",action="store_true")
    args=parser.parse_args()
    args.out.mkdir()
    specs=list(product((12.99,12.9997),(-1.0,-.5,0,.5,1.0),(0.,.025,.075),
                       (0.,.15,.32,np.pi/4),(.05,.35,.65,.95),(0.,.25,.5,.75),(0.,.025,.065),(args.sliding_shoulders,)))
    with ProcessPoolExecutor(5) as pool, (args.out/"trials.jsonl").open("w") as stream:
        for i,(r,q) in enumerate(pool.map(trial,specs,chunksize=8)):
            if len(q)>=163:
                dest=args.out/f"seed_{i:04}.npy"
                np.save(dest,q)
                r["seed"]=dest.name
                if r["slack"]==0:
                    cert=refit(center(q,r["L"]),r["L"],.04)
                    v=checks(q if cert is None else cert[1])
                    r["v20"]=v
                    if all(c["side"] is not None and float(c["side"])<r["L"] for c in v.values()):
                        r["verified_below_box"]=True
            print(json.dumps(r),file=stream,flush=True)

if __name__=="__main__":
    main()
