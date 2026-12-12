"""Screen interlocking two-donor placements by continuous relative translation."""
import argparse
import ctypes as C
import hashlib
import json
import math
from pathlib import Path

import numpy as np
from autoresearch.common.geometry import groups, grid_side, save_candidates
from autoresearch.common.score_official import verify
from .caliper_audit import turn
from .insert_configuration import Overlay, rectangles, fixed_vertices, ring
from .vacancy_relax import check, repair_uniform

PAD=2e-7
class ChunkedOverlay(Overlay):
    def find(self,rings,domain):
        # Difference distributes over successive blocker batches. Stop as
        # soon as no translation remains, before unioning all pair obstacles.
        free=self.decode("POLYGON("+ring(domain)+")")
        h=self.h
        try:
            for start in range(0,len(rings),144):
                poly=self.decode("MULTIPOLYGON("+",".join("("+ring(x)+")" for x in rings[start:start+144])+")")
                covered=self.union(h,poly)
                self.free(h,poly)
                if not covered:
                    raise RuntimeError("overlay union failed")
                nxt=self.difference(h,free,covered)
                self.free(h,covered)
                if not nxt:
                    raise RuntimeError("overlay difference failed")
                self.free(h,free)
                free=nxt
                status=self.empty(h,free)
                if status==1:
                    return None
                if status!=0:
                    raise RuntimeError("invalid empty predicate")
            p=self.point(h,free)
            if not p:
                raise RuntimeError("expected witness point")
            try:
                x,y=C.c_double(),C.c_double()
                if self.x(h,p,C.byref(x))!=1 or self.y(h,p,C.byref(y))!=1:
                    raise RuntimeError("expected point coordinates")
                return x.value,y.value
            finally:
                self.free(h,p)
        finally:
            self.free(h,free)

BEARINGS=np.pi/180*np.array([0,22.5,-22.5,45,90,135,180,270])

def span(p):
    return np.ptp(fixed_vertices(p),axis=(0,1))

def condition(A,B,L):
    va,vb=fixed_vertices(A),fixed_vertices(B)
    la,ha=va.min(axis=(0,1)),va.max(axis=(0,1))
    lb,hb=vb.min(axis=(0,1)),vb.max(axis=(0,1))
    if np.any(ha-la>=L-PAD) or np.any(hb-lb>=L-PAD):
        return None
    d0=ha-L-lb+PAD
    d1=la+L-hb-PAD
    return d0,d1

def obstacles(A,B,lo,hi):
    shift=A[:,None,:2]-B[None,:,:2]
    hA=.5*(abs(np.cos(A[:,2]))+abs(np.sin(A[:,2])))
    hB=.5*(abs(np.cos(B[:,2]))+abs(np.sin(B[:,2])))
    hw=hA[:,None]+hB+PAD
    nearby=np.all((shift+hw[...,None]>=lo)&(shift-hw[...,None]<=hi),axis=2)
    j,i=np.where(nearby.T)
    if not len(i):
        return []
    turns=(np.pi/2)*np.arange(4)
    a=np.remainder(np.column_stack((A[i,2,None]+turns,B[j,2,None]+turns)),2*np.pi)
    e=np.stack((np.cos(a),np.sin(a)),axis=-1)*(1+PAD)
    order=np.argsort(a,axis=1,kind="stable")
    v=np.take_along_axis(e,order[...,None],axis=1).cumsum(axis=1)
    return v-v.mean(axis=1,keepdims=True)+shift[i,j,None,:]

def fit(overlay,A,B,L):
    cond=condition(A,B,L)
    if cond is None:
        return None,False,0
    lo,hi=cond
    r=obstacles(A,B,lo,hi)
    shift=(lo+hi)/2 if not len(r) else overlay.find(r,rectangles(lo,hi))
    if shift is None:
        return None,True,len(r)
    q=B.copy()
    q[:,:2]+=shift
    return np.vstack((A,q)),True,len(r)

def controls(overlay):
    A=np.array([[0.,0.,0.],[2.01,2.01,0.]])
    B=np.array([[2.01,0.,0.],[0.,2.01,0.]])
    q,checked,c=fit(overlay,A,B,3.012)
    assert checked and q is not None
    _,side=check(q)
    assert side is not None and side<3.012
    C=np.array([[0.,0.,0.],[1.00001,0.,0.],[0.,1.00001,0.],[1.00001,1.00001,0.]])
    q,checked,c=fit(overlay,C,C,2.10)
    assert checked and q is None and c>0
    return dict(interlocking_diagonals_side=side,overfull_within_each_input_span_rejected=True)

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("baseline",type=Path)
    parser.add_argument("out",type=Path)
    parser.add_argument("--pairs",type=int,default=80)
    args=parser.parse_args()
    args.out.mkdir(parents=True,exist_ok=True)
    by_n={n:(r,np.asarray(r,float)) for n,r in groups(args.baseline)}
    predicted={n:min(grid_side(n),span(p).max()) for n,(_,p) in by_n.items()}
    donors={n:repair_uniform(p)[0] for n,(_,p) in by_n.items()}
    # Synthetic small donors are legal deterministic grid rectangles, and
    # are used to include shapes not normally present as S13 groups.
    variants={n:[(p,"S13")] for n,p in donors.items()}
    for h in range(1,6):
        for w in range(h,9):
            n=h*w
            p=np.array([(i*1.000001,j*1.000001,0.) for j in range(h) for i in range(w)])
            variants.setdefault(n,[]).append((p,f"grid{w}x{h}"))
    pool=[]
    cache={}
    for i,A in donors.items():
        w=span(A).max()
        for j in sorted(k for k in variants if 2<=k<=min(i,33)):
            n=i+j
            if n>1000 or n in (28,65,106,155):
                continue
            L=predicted.get(n,grid_side(n))-1e-6
            if w>=L:
                continue
            for B,kind in variants[j]:
                if span(B).max()>=L:
                    # Diagonal reorientation may make the small body fit.
                    if min(span(B))>=L:
                        continue
                benefit=(L-max(w,math.sqrt(n)))/math.sqrt(n)
                # Select both high ideal improvements and distinct large bins.
                pool.append((benefit,i,j,kind,A,B,L))
    bins={}
    for r in sorted(pool,key=lambda r:(-r[0],r[1],r[2],r[3])):
        bins.setdefault((r[1]+r[2])//100,[]).append(r)
    ranked=[]
    for d in range(max(map(len,bins.values()),default=0)):
        for ns in sorted(bins,reverse=True):
            if d<len(bins[ns]):
                ranked.append(bins[ns][d])
                if len(ranked)==args.pairs:
                    break
        if len(ranked)==args.pairs:
            break
    overlay=ChunkedOverlay()
    tested=[]
    offers={}
    find=[]
    try:
        ctl=controls(overlay)
        reference=Overlay()
        try: controls(reference)
        finally: reference.close()
        for _,i,j,kind,A,B,L in ranked:
            n=i+j
            for flip in (False,True):
                for t in BEARINGS:
                    key=j,kind,flip,t
                    if key not in cache:
                        p=B.copy()
                        if flip:
                            p[:,0]*=-1
                            p[:,2]*=-1
                        cache[key]=turn(p,-t)
                    q,checked,c=fit(overlay,A,cache[key],L)
                    if checked:
                        tested.append([i,j,kind,bool(flip),float(t),c])
                    if q is None:
                        continue
                    rows,side=check(q)
                    old=verify((n,by_n[n][0])) if n in by_n else None
                    base=min(grid_side(n),float(old[2])) if old and old[2] is not None else grid_side(n)
                    row=dict(n=n,i=i,j=j,kind=kind,flip=flip,t=float(t),base=base,side=side)
                    find.append(row)
                    print(row,flush=True)
                    if side is not None and side<base-1e-7 and (n not in offers or side<offers[n][0]):
                        offers[n]=(side,rows,(base-side)/math.sqrt(n))
    finally:
        overlay.close()
    info=dict(baseline_sha256=hashlib.sha256(args.baseline.read_bytes()).hexdigest(),
              selected_pairs=len(ranked),available_pairs=len(pool),passed_bounding_box=len(tested),
              pair_obstacles=sum(r[-1] for r in tested), tested=tested,
              ranked=[r[1:4] for r in ranked],controls=ctl,nonempty_translations=find,
              offers={n:o[0] for n,o in offers.items()},gain=math.fsum(o[2] for o in offers.values()))
    (args.out/"receipt.json").write_text(json.dumps(info,separators=(",",":"))+"\n")
    save_candidates(args.out/"offers.csv",{n:o[1] for n,o in offers.items()})
    print("screened",len(ranked),"overlays",len(tested),"offers",info["offers"],flush=True)

if __name__=="__main__":
    main()
