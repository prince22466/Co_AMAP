"""Continuous all-bearing reentry over freely translated specific rigid crops."""
import argparse,ctypes as C,itertools,json,math
from pathlib import Path
import numpy as np
from scipy.spatial import ConvexHull
from .crop import prep,reconstruct
from ..ultra_115_mobile_aperture.mobile import common_polygon,clique
from ..ultra_190_y.aperture import Aperture,ring,rectangle
from ..ultra_318.strike import verts,hv,intra,validate
from ..ultra_58_crossweave.crossweave import graph
from ..ultra_115_mobile_aperture.outlier import append_boxes

E=8e-7
NB=48

def raw(ov,P,L,w,bin_mode):
    V=verts(P)
    precision=NB if bin_mode else 144
    bounds=[];sites=[];meta=[]
    for i in range(precision):
        l,h=np.pi/2*np.array([i,i+1])/precision
        a=.5*(l+h) if bin_mode else i*(np.pi/2)/precision
        if bin_mode:
            sup=.5*min(abs(np.cos(l))+abs(np.sin(l)),abs(np.cos(h))+abs(np.sin(h)))-E
            # Erode both material and entrants; feasible contacts then
            # have positive margin from obstacle polygon boundaries.
            C0=common_polygon(a,.5*(h-l),np.zeros(2),steps=3)
            z=(V-P[:,None,:2])*(1-2*E)+P[:,None,:2]
        else:
            sup=.5*(abs(np.cos(a))+abs(np.sin(a)))+E
            C0=verts(np.array([[0,0,a]]))[0]*(1+4*E)
            z=V
        lo=sup-w[0];hi=L-sup+w[1]
        W=ov.poly(rectangle(lo[0],lo[1],hi[0],hi[1]))
        O=(z[:,:,None,:]+C0[None,None,:,:]).reshape(len(P),-1,2)
        U=[q[ConvexHull(q).vertices] for q in O]
        H=ov.decode('MULTIPOLYGON('+','.join('('+ring(x)+')' for x in U)+')')
        G=ov.union(ov.h,H)
        A=ov.difference(ov.h,W,G)
        assert A
        try:
            if bin_mode:
                append_boxes(bounds,i,ov,A)
            else:
                for q in ov.polygons(A):
                    p=ov.point(ov.h,q);x=C.c_double();y=C.c_double()
                    assert ov.x(ov.h,p,C.byref(x))==1 and ov.y(ov.h,p,C.byref(y))==1
                    ov.free(ov.h,p)
                    sites.append([x.value,y.value,a])
                    for r in ov.rings(q):
                        for xx,yy in r[:-1]:sites.append([xx,yy,a])
                meta.append(ov.area(A))
        finally:
            for ptr in (A,G,H,W):ov.free(ov.h,ptr)
    return np.array(bounds).reshape(-1,5),np.array(sites).reshape(-1,3),meta

def exact_selections(P,Q,L,limit=250):
    if not len(Q):return P
    V=verts(P).reshape(-1,2);lo=V.min(axis=0);hi=V.max(axis=0)
    good=(graph(P,Q)>2e-8).all(axis=0)
    W=verts(Q).reshape(len(Q),4,2);ql=W.min(axis=1);qh=W.max(axis=1)
    good&=(np.maximum(hi[None,:],qh)-np.minimum(lo[None,:],ql)<L-2*E).all(axis=1)
    Q=Q[good];ql=ql[good];qh=qh[good]
    if not len(Q):return P
    if len(Q)>limit:
        rng=np.random.default_rng(8558)
        take=rng.permutation(len(Q))[:limit];Q=Q[take];ql=ql[take];qh=qh[take]
    G=graph(Q,Q)>2e-8
    for i in range(len(Q)):
        G[i]&=(np.maximum(np.maximum(hi[None,:],qh[i]),qh)-
               np.minimum(np.minimum(lo[None,:],ql[i]),ql)<L-2*E).all(axis=1)
    best=[]
    for i in range(len(Q)):
        c=[i];v=np.flatnonzero(G[i])
        while len(v):
            d=int(v[G[v][:,v].sum(axis=1).argmax()])
            c.append(d);v=v[G[d,v]]
        if len(c)>len(best):best=c
    Q=np.r_[P,Q[best]]
    V=verts(Q).reshape(-1,2)
    assert np.ptp(V,axis=0).max()<L-1e-7 and intra(Q)>2e-8
    Q[:,:2]+=.5*(L-V.max(axis=0)-V.min(axis=0))
    return Q

def main():
    a=argparse.ArgumentParser(description=__doc__);a.add_argument('run',type=Path);args=a.parse_args();out=args.run
    D=prep(out,1000);R=json.loads((out/'report.json').read_text())
    A=[];ov=Aperture()
    try:
        for record in R['records']:
            L=record['width'];best=None;info=[]
            # Restrict to dense available crops, not an overlay proof for
            # every equal-count event corner in the raw crop search.
            for row in record['ranked'][:18]:
                P=reconstruct(D[row[0]],row,L)
                V=verts(P).reshape(-1,2)
                w=np.maximum(np.array([L-V.max(axis=0),V.min(axis=0)]),0.)
                B,_,_=raw(ov,P,L,w,bin_mode=True)
                C,edges=clique(B,NB)
                cap=len(P)+len(C)
                x=dict(donor=row[0],core=len(P),translation_halfspan=w.tolist(),cap=cap,
                       options=len(B),clique_edges=edges)
                Q=P
                if cap>max(len(P),record['n_best']-1):
                    _,S,_=raw(ov,P,L,w,bin_mode=False)
                    Q=exact_selections(P,S,L);x['actual']=len(Q);x['candidate_sites']=len(S)
                if best is None or len(Q)>len(best):
                    best=Q
                    if len(Q)>len(P):x['witness']=validate(out,Q,len(Q),L)
                info.append(x)
                print(L,row[0],len(P),cap,len(Q),flush=True)
            A.append(dict(width=L,actual=len(best),upper=max(p['cap'] for p in info),records=info))
            (out/'overlay.json').write_text(json.dumps(A,indent=2)+'\n')
    finally:ov.close()

if __name__=='__main__':main()
