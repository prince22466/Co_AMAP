"""One paid true upright shoulder tile: can two new tiles share the registration?"""
import argparse,json,math
from pathlib import Path
import numpy as np
from scipy.spatial import cKDTree
from .notches import (Shapes,E,cut,sweep,offset_rect,point,ring,
        control,select)
from .shoulders import make,sources,PITCH,PAD,AVOID
from ..ultra_318.strike import verts,intra,validate,V20

def region(ov,X,F,L,delta,upper):
    d=-E if upper else E
    lo=np.full(2,-E if upper else 0.)
    hi=delta+(E if upper else -E)
    if np.any(hi-lo<1e-10):return []
    A=cut(ov,X,np.full(2,.5+d)-hi,np.full(2,L-.5-d)-lo,upper)
    B=cut(ov,F,np.full(2,.5+d),np.full(2,L-.5-d),upper)
    U,_=sweep(ov,A,lo,hi);G=ov.intersect(ov.h,B,U)
    assert G
    for p in (U,B):ov.free(ov.h,p)
    return A,G,lo,hi

def movement(ov,A,y,tlo,thi):
    W=ov.poly(offset_rect(y-thi,y-tlo))
    U=ov.intersect(ov.h,A,W)
    assert U
    try:
        pol=[]
        for p in ov.polygons(U):
            S=ov.rings(p)
            pol.append('('+','.join(ring(y-np.asarray(u)[:-1]) for u in S)+')')
        if not pol:return ov.decode('POLYGON EMPTY')
        return ov.decode('MULTIPOLYGON('+','.join(pol)+')')
    finally:
        for q in (W,U):ov.free(ov.h,q)

def choose_2(ov,X,F,L,delta):
    R=region(ov,X,F,L,delta,True)
    if not R:return None,dict(necessary_span=[0.,0.],zero_or_one=True)
    A,G,lo,hi=R
    try:
        p=list(ov.polygons(G))
        if not len(p):return None,dict(necessary_span=[0.,0.],zero_or_one=True)
        s=np.array([ov.coords(q) for q in p])
        span=s[:,2:].max(axis=0)-s[:,:2].min(axis=0)
        data=dict(necessary_span=span.tolist(),upper_components=len(p),
                  zero_or_one=bool(np.max(span)<1.-3*E))
        if data['zero_or_one']:return None,data
    finally:
        for q in (A,G):ov.free(ov.h,q)
    R=region(ov,X,F,L,delta,False)
    if not R:return None,data
    A,G,lo,hi=R
    try:
        C=[]
        for q in ov.polygons(G):
            s=np.array(point(ov,q));C.append(s)
            for V in ov.rings(q):
                v0=np.asarray(V[:-1]);C.extend(.999*v0+.001*s)
        if len(C)<2:return None,data
        C=np.array(C,float)
        if len(C)>150:
            ix=np.concatenate([np.argsort(C[:,a])[:36] for a in range(2)]+
                              [np.argsort(-C[:,a])[:36] for a in range(2)])
            C=C[np.unique(ix)]
        i,j=np.triu_indices(len(C),1)
        dis=np.max(abs(C[i]-C[j]),axis=1)
        overlap=dis>=1.+3*E
        i,j,dds=i[overlap],j[overlap],dis[overlap]
        cache={}
        try:
            for k in np.argsort(-dds)[:160]:
                i0,j0=int(i[k]),int(j[k])
                if i0 not in cache:cache[i0]=movement(ov,A,C[i0],lo,hi)
                if j0 not in cache:cache[j0]=movement(ov,A,C[j0],lo,hi)
                U=ov.intersect(ov.h,cache[i0],cache[j0]);assert U
                try:
                    for part in ov.polygons(U):
                        t=np.asarray(point(ov,part));P=X.copy();P[:,:2]+=t
                        Q=np.r_[P,F,np.c_[C[[i0,j0]],np.zeros(2)]]
                        w=verts(Q)
                        if w.min()>=0 and w.max()<=L and intra(Q)>2.e-8:
                            data.update(shift=t.tolist(),entries=C[[i0,j0]].tolist(),tested_sites=len(C))
                            return Q,data
                finally:ov.free(ov.h,U)
        finally:
            for k in cache.values():ov.free(ov.h,k)
        data['tested_sites']=len(C);data['shared_test']='sampled actual guarded sites only'
        return None,data
    finally:
        for p in (A,G):ov.free(ov.h,p)

def positive(out,ov):
    L=3.10;u=3;r=t=1
    X=np.array([[.5+PAD,.5+PAD,0.],[.5+PAD+PITCH,.5+PAD,0.],[.5+PAD,.5+PAD+PITCH,0.]])
    F=np.array([[L-PITCH+.5,PAD+j*PITCH+.5,0.] for j in range(u)]+
               [[PAD+j*PITCH+.5,L-PITCH+.5,0.] for j in range(u-r)])
    d=np.array([L-PITCH,L-PITCH])-verts(X).reshape(-1,2).max(axis=0)
    # Remove the top-right upright of the complete right shoulder,
    # leaving seven units and two actual vacancies.
    Q,proof=choose_2(ov,X,np.delete(F,2,axis=0),L,d)
    assert Q is not None,proof
    return dict(control=validate(out,Q,len(Q),L),proof=proof)

def main():
    a=argparse.ArgumentParser(description=__doc__);a.add_argument('primary',type=Path);a.add_argument('out',type=Path)
    args=a.parse_args();out=args.out;out.mkdir(exist_ok=True,parents=True)
    D,ref=sources();R=json.loads((args.primary/'report.json').read_text())
    ov=Shapes()
    try:
        A=dict(official=V20,control=positive(out,ov),records=[],offers=[])
        # A stratified slice of at most 15 frames, two independent
        # paid shoulder choices per frame.
        for j,o in enumerate(select(R,15)):
            X,F=make(o,D);L=o['width'];m=o['capacity'];r=o['right'];t=o['top'];u=o['row']
            delta=np.array([L-r*PITCH,L-t*PITCH])-verts(X).reshape(-1,2).max(axis=0)
            dd,ix=cKDTree(X[:,:2]).query(F[:,:2])
            idx=[]
            if r:idx.append(int(np.argmin(dd[:r*u])))
            if t:idx.append(int(r*u+np.argmin(dd[r*u:])))
            if len(idx)==1:
                k=int(np.argsort(dd)[1]);idx.append(k)
            for k in idx:
                part=np.delete(F,k,axis=0)
                V,T=choose_2(ov,X,part,L,delta)
                row=dict(source=o,paid=k,info=T)
                if V is not None and len(V) not in AVOID:
                    q=out/f'{j}_{k}';q.mkdir(exist_ok=True)
                    v=validate(q,V,len(V),L)
                    row['gain']=float((ref[len(V)]-v['side'])/np.sqrt(len(V)))
                    v['path']=f'{q.name}/{v["file"]}';row['witness']=v
                    if row['gain']>1e-8:A['offers'].append(row)
                A['records'].append(row)
                print(j,o['destination'],m,k,T.get('necessary_span'),None if V is None else len(V),flush=True)
                (out/'report.json').write_text(json.dumps(A,separators=(',',':'))+'\n')
    finally:ov.close()

if __name__=='__main__':main()
