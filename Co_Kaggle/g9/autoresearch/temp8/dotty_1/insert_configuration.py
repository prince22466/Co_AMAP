"""Continuous insertion tolerance screen via Minkowski obstacles and GEOS."""
import argparse
import ctypes as C
from ctypes.util import find_library
import hashlib
import json
import math
from pathlib import Path

import numpy as np
from autoresearch.common.geometry import groups, grid_side, save_candidates
from autoresearch.common.score_official import verify
from .contact_slope import vertices
from .vacancy_relax import check, repair_uniform

PAD=2e-7
ANGLES=np.remainder(np.pi/180*np.array([0,45,22.5,-22.5,11.25,-11.25,33.75,-33.75]),np.pi/2)

class Overlay:
    def __init__(self):
        self.lib=C.CDLL(find_library("geos_c"))
        P=C.c_void_p
        I=C.c_int
        D=C.c_double
        self.init=self.bind("GEOS_init_r",P)
        self.finish=self.bind("GEOS_finish_r",None,P)
        self.h=self.init()
        self.make=self.bind("GEOSWKTReader_create_r",P,P)
        self.read=self.bind("GEOSWKTReader_read_r",P,P,P,C.c_char_p)
        self.release_reader=self.bind("GEOSWKTReader_destroy_r",None,P,P)
        self.free=self.bind("GEOSGeom_destroy_r",None,P,P)
        self.union=self.bind("GEOSUnaryUnion_r",P,P,P)
        self.difference=self.bind("GEOSDifference_r",P,P,P,P)
        self.empty=self.bind("GEOSisEmpty_r",C.c_byte,P,P)
        self.point=self.bind("GEOSPointOnSurface_r",P,P,P)
        self.x=self.bind("GEOSGeomGetX_r",I,P,P,C.POINTER(D))
        self.y=self.bind("GEOSGeomGetY_r",I,P,P,C.POINTER(D))
        self.reader=self.make(self.h)
    def bind(self,name,ret,*args):
        f=getattr(self.lib,name)
        f.restype,f.argtypes=ret,args
        return f
    def close(self):
        self.release_reader(self.h,self.reader)
        self.finish(self.h)
    def decode(self,s):
        g=self.read(self.h,self.reader,s.encode("ascii"))
        if not g:
            raise RuntimeError("GEOS could not read generated polygon")
        return g
    def find(self,rings,domain):
        pointers=[]
        h=self.h
        try:
            geom=self.decode("MULTIPOLYGON("+",".join("("+ring(x)+")" for x in rings)+")")
            pointers.append(geom)
            tile_domain=self.decode("POLYGON("+ring(domain)+")")
            pointers.append(tile_domain)
            covered=self.union(h,geom)
            if not covered:
                raise RuntimeError("overlay union failed")
            pointers.append(covered)
            free=self.difference(h,tile_domain,covered)
            if not free:
                raise RuntimeError("overlay difference failed")
            pointers.append(free)
            status=self.empty(h,free)
            if status==1:
                return None
            if status!=0:
                raise RuntimeError("overlay returned invalid empty predicate")
            p=self.point(h,free)
            if not p:
                raise RuntimeError("overlay failed to find a point")
            pointers.append(p)
            x,y=C.c_double(),C.c_double()
            if self.x(h,p,C.byref(x))!=1 or self.y(h,p,C.byref(y))!=1:
                raise RuntimeError("expected point coordinates")
            return x.value,y.value
        finally:
            for g in reversed(pointers):
                self.free(h,g)

def ring(p):
    p=np.vstack((p,p[0]))
    return "("+",".join(f"{x:.17g} {y:.17g}" for x,y in p)+")"

def fixed_vertices(p):
    return p[:,None,:2]+vertices(p)

def rectangles(low,hi):
    x,y=low
    u,v=hi
    return np.array([[x,y],[u,y],[u,v],[x,v]])

def obstacle_rings(hov,angle):
    # Minkowski boundaries merge the eight directed square edges in
    # bearing order. The mean vertex equals the donor center by symmetry.
    edge=hov[:,2]-hov[:,0]
    ang=np.arctan2(edge[:,1],edge[:,0])
    turns=(np.pi/2)*np.arange(4)
    bearings=np.remainder(np.column_stack((ang[:,None]+turns,
                       np.broadcast_to(angle+turns,(len(ang),4)))),2*np.pi)
    lens=np.array([1.]*4+[1+PAD]*4)
    e=np.stack((np.cos(bearings)*lens,np.sin(bearings)*lens),axis=-1)
    order=np.argsort(bearings,axis=1,kind="stable")
    ringbase=np.take_along_axis(e,order[...,None],axis=1).cumsum(axis=1)
    return ringbase-ringbase.mean(axis=1,keepdims=True)+hov.mean(axis=1,keepdims=True)

def center_insert(overlay,hov,L,angle):
    v=vertices(np.array([[0.,0.,angle]]))[0]*(1+PAD)
    hw=float(np.max(abs(v)))
    lo,hi=hov.min(axis=(0,1)),hov.max(axis=(0,1))
    # Box can slide relative to fixed donor. Each permissible center must
    # not push either span beyond L. Donor side separately tested.
    d0=hi-L+hw+PAD
    d1=lo+L-hw-PAD
    if np.any(hi-lo>L) or np.any(d0>=d1):
        return None
    rings=obstacle_rings(hov,angle)
    pt=overlay.find(rings,rectangles(d0,d1))
    return (*pt,angle) if pt is not None else None

def controls(overlay):
    # Compare edge merging with the independent hull of all 16 vertex sums.
    from scipy.spatial import ConvexHull
    rng=np.random.default_rng(55183)
    probe=rng.uniform(-2,2,(24,3))
    hv=fixed_vertices(probe)
    angle=.354
    inp=vertices(np.array([[0.,0.,angle]]))[0]*(1+PAD)
    ob=obstacle_rings(hv,angle)
    expected=(hv[:,:,None,:]-inp[None,None,:,:]).reshape(-1,16,2)
    err=max(abs(ConvexHull(a).volume-ConvexHull(b).volume) for a,b in zip(ob,expected))
    assert err<1e-12,err
    q=np.array([(i,j,0.) for j in range(3) for i in range(3)])
    p=np.delete(q,4,axis=0); p[:,:2]*=1+1.5e-6
    loc=center_insert(overlay,fixed_vertices(p),3.00001,0.)
    assert loc is not None and np.linalg.norm(np.array(loc[:2])-[1,1])<1e-5
    _,side=check(np.vstack((p,loc)))
    assert side is not None and side<=3.00001
    assert center_insert(overlay,fixed_vertices(q),3.00001,0.) is None
    # A two-cell horizontal donor has no spare x span but free y span.
    # Must support an insertion on a different y side without a pinned origin.
    p=np.array([[4.,4.,0.],[5.000002,4.,0.]])
    loc=center_insert(overlay,fixed_vertices(p),2.00001,0.)
    assert loc is not None
    _,partial=check(np.vstack((p,loc)))
    assert partial is not None and partial<=2.00001
    return dict(control_nine=side,control_shifted_three=partial,full_grid_rejects=True,minkowski_area_error=err)

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("baseline",type=Path)
    parser.add_argument("out",type=Path)
    parser.add_argument("--angles",type=int,default=8)
    args=parser.parse_args()
    args.out.mkdir(parents=True,exist_ok=True)
    by_n={n:(r,np.asarray(r,float)) for n,r in groups(args.baseline)}
    predicted={n:min(grid_side(n),np.ptp(fixed_vertices(p),axis=(0,1)).max()) for n,(_,p) in by_n.items()}
    finds=[]
    offers={}
    checked=[]
    overlay=Overlay()
    try:
        ctl=controls(overlay)
        for n,(r,p) in by_n.items():
            dest=n+1
            if dest>1000 or dest in (28,65,106,155):
                continue
            L=predicted.get(dest,grid_side(dest))-1e-6
            p,_=repair_uniform(p)
            p[:,:2]=(p[:,:2]-p[:,:2].mean(axis=0))*(1+5e-7)+p[:,:2].mean(axis=0)
            hov=fixed_vertices(p)
            if np.ptp(hov,axis=(0,1)).max()>=L:
                continue
            checked.append(dest)
            for angle in ANGLES[:args.angles]:
                loc=center_insert(overlay,hov,L,angle)
                if loc is None:
                    continue
                rows,side=check(np.vstack((p,loc)))
                old=verify((dest,by_n[dest][0])) if dest in by_n else None
                base=min(grid_side(dest),float(old[2])) if old and old[2] is not None else grid_side(dest)
                entry=dict(n=dest,angle=float(angle),candidate=side,baseline=base)
                finds.append(entry)
                print(entry,flush=True)
                if side is not None and side<base-1e-7 and (dest not in offers or side<offers[dest][0]):
                    offers[dest]=(side,rows,(base-side)/math.sqrt(dest))
    finally:
        overlay.close()
    info=dict(baseline_sha256=hashlib.sha256(args.baseline.read_bytes()).hexdigest(),
              angles=ANGLES[:args.angles].tolist(),control=ctl,checked=checked,
              candidate_attempts=finds,offers={n:o[0] for n,o in offers.items()},
              local_score_gain=math.fsum(o[2] for o in offers.values()))
    (args.out/"receipt.json").write_text(json.dumps(info,indent=2)+"\n")
    save_candidates(args.out/"offers.csv",{n:o[1] for n,o in offers.items()})
    print("checked",len(checked),"placements",len(checked)*args.angles,"offers",info["offers"],flush=True)

if __name__=="__main__":
    main()
