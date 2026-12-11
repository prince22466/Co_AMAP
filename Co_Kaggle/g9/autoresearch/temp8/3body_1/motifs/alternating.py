"""Analytic alternating-rectangle pinwheel bound screen."""
import argparse
import json
import math
from pathlib import Path
import numpy as np
from closure import load,side
from pinwheel import normalize,rotated

def catalog(layouts):
    # Dimension buckets remove equivalent shapes from a finite screen.
    # Retain exact dimensions of the most populated motif per bucket.
    store={}
    def add(n,a,b,tag):
        if a<=32 and b<=a:
            key=(round(a,2),round(b,2))
            if key not in store or n>store[key][0]:
                store[key]=(n,a,b,tag)
    for k in range(1,17):
        for j in range(1,k+1):
            add(k*j,k,j,["grid",k,j])
    for n,p in layouts.items():
        if n>285:continue
        for t in (0.,.04,.09,.16,.28,.41,.62,np.pi/4):
            q,a,b=normalize(rotated(p,t))
            add(n,a,b,["donor",n,t])
    return list(store.values())

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("baseline",type=Path)
    parser.add_argument("output",type=Path)
    args=parser.parse_args()
    p=load(args.baseline)
    old=np.array([0]+[min(side(p[n]) if n in p else math.inf,1+math.isqrt(n-1)) for n in range(1,1001)])
    motifs=catalog(p)
    v=np.array([r[:3] for r in motifs])
    n,a,b=v.T
    best_side=np.full(1001,np.inf)
    best_recipe={}
    states=0
    for i,(m,c,d) in enumerate(v):
        # Horizontal rectangles (a×b), vertical rectangles (d×c)
        # and a central hole of width L-2d and height L-2b.
        L=np.maximum.reduce((a+d,c+b,2*b,np.full(len(a),2*d)))+8e-8
        mid=np.floor(np.maximum(0,L-2*d-6e-8))*np.floor(np.maximum(0,L-2*b-6e-8))
        N=np.minimum(1000,(2*n+2*m+mid).astype(int))
        for j,(count,D) in enumerate(zip(N,L)):
            if D>33:continue
            states+=1
            if D<best_side[count]:
                best_side[count]=D
                best_recipe[count]=(i,j)
    best_tail=np.minimum.accumulate(best_side[::-1])[::-1]
    wins=[int(n) for n in np.flatnonzero(best_tail<old-2e-7) if n]
    # Geometric opportunities need construction and verification
    # before being treated as candidates.
    result=dict(motifs=len(motifs),states=states,geometric_wins=wins,
                side_by_target={n:float(best_tail[n]) for n in (65,75,94,163,219,242,250,282,309,318,456,738)})
    if wins:
        result["proposals"]=[]
        for n in wins:
            k=n+int(np.argmin(best_side[n:]))
            i,j=best_recipe[k]
            result["proposals"].append(dict(n=n,count=k,side=float(best_tail[n]),horizontal=motifs[j],vertical=motifs[i]))
    args.output.write_text(json.dumps(result,indent=2)+"\n")

if __name__=="__main__":
    main()
