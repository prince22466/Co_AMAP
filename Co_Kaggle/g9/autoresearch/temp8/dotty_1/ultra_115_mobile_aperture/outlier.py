"""One arbitrary escaping donor, every other independently guarded."""
import argparse,hashlib,itertools,json,math
from pathlib import Path
import numpy as np
from scipy.spatial import ConvexHull
from .mobile import (
    EPS,BASE,V20,Aperture,rectangle,ring,clique,common_polygon,centered,donors,support)

N=48
L=10.99995

def append_boxes(out,i,ov,A):
    for poly in ov.polygons(A):
        x0,y0,x1,y1=ov.coords(poly)
        nx=max(1,int(np.ceil((x1-x0)/.32)));ny=max(1,int(np.ceil((y1-y0)/.32)))
        if nx==ny==1:
            out.append((i,x0-EPS,y0-EPS,x1+EPS,y1+EPS))
        else:
            X=np.linspace(x0,x1,nx+1);Y=np.linspace(y0,y1,ny+1)
            for j,k in itertools.product(range(nx),range(ny)):
                clip=ov.poly(rectangle(X[j]-EPS,Y[k]-EPS,X[j+1]+EPS,Y[k+1]+EPS))
                T=ov.intersect(ov.h,poly,clip)
                assert T
                try:
                    for part in ov.polygons(T):
                        a,b,c,d=ov.coords(part)
                        out.append((i,a-EPS,b-EPS,c+EPS,d+EPS))
                finally:
                    ov.free(ov.h,T);ov.free(ov.h,clip)

def capacity(P,ov,r,degree):
    a=P[:,2];tau=np.deg2rad(degree)
    near_axis=np.ceil((a-tau)/(np.pi/2))<=np.floor((a+tau)/(np.pi/2))
    w=np.where(near_axis,.5,.5*np.minimum(support(a-tau),support(a+tau)))-EPS
    low=np.maximum(P[:,:2]-r,w[:,None]);high=np.minimum(P[:,:2]+r,L-w[:,None])
    assert np.all(high>=low)
    mid=(low+high)*.5
    R=(high-low)*.5
    n=len(P)
    B=[c+common_polygon(theta,tau,rr) for c,theta,rr in zip(mid,a,R)]
    full=[];released=[[] for _ in P]
    for i in range(N):
        aa,bb=np.pi/2*np.array([i,i+1])/N;z=.5*(aa+bb)
        v=.5*min(float(support(aa)),float(support(bb)))-EPS
        zz=common_polygon(z,.5*(bb-aa),np.zeros(2),steps=2)
        obs=[(q[:,None,:]+zz[None,:,:]).reshape(-1,2) for q in B]
        obs=[q[ConvexHull(q).vertices] for q in obs]
        X=np.array([q.min(axis=0) for q in obs]);Y=np.array([q.max(axis=0) for q in obs])
        Rg=[ring(q) for q in obs];W=ov.poly(rectangle(v,v,L-v,L-v))
        def union(js):
            raw=ov.decode('MULTIPOLYGON('+','.join('('+Rg[j]+')' for j in js)+')')
            val=ov.union(ov.h,raw);ov.free(ov.h,raw);assert val
            return val
        U=union(range(n));A=ov.difference(ov.h,W,U);assert A
        try:
            append_boxes(full,i,ov,A)
            for j in range(n):
                neighbors=np.flatnonzero(np.all(np.maximum(X[j],X)<=np.minimum(Y[j],Y)+EPS,axis=1)&
                                         (np.arange(n)!=j))
                u=ov.poly(obs[j]);T=ov.intersect(ov.h,u,W);assert T
                ov.free(ov.h,u)
                try:
                    if not len(neighbors):
                        append_boxes(released[j],i,ov,T);continue
                    O=union(neighbors)
                    K=ov.difference(ov.h,T,O);assert K
                    try:append_boxes(released[j],i,ov,K)
                    finally:ov.free(ov.h,K);ov.free(ov.h,O)
                finally:ov.free(ov.h,T)
        finally:
            ov.free(ov.h,A);ov.free(ov.h,U);ov.free(ov.h,W)
    cover,_=clique(np.array(full).reshape(-1,5),N)
    records=[]
    for j in range(n):
        U=full+released[j]
        Q,edges=clique(np.array(U).reshape(-1,5),N)
        records.append(dict(j=j,original=P[j].tolist(),cover=Q,
                            extra_boxes=released[j],edges=edges,cap=n-1+len(Q)))
    return dict(width=L,move=r,rotation=degree,bins=N,donor=n,
                max_cap=max(r['cap'] for r in records),full_boxes=full,full_cover=cover,records=records)

def main():
    a=argparse.ArgumentParser(description=__doc__);a.add_argument('out',type=Path);args=a.parse_args()
    args.out.mkdir(exist_ok=True,parents=True)
    b=Path('submission_13.csv')
    assert hashlib.sha256(b.read_bytes()).hexdigest()==BASE
    assert hashlib.sha256(Path('autoresearch/common/official_v20.ipynb').read_bytes()).hexdigest()==V20
    D=donors(b);out=[];ov=Aperture()
    try:
        for n,r,a in ((109,.175,9.),(110,.175,9.),(109,.20,10.),(110,.20,10.)):
            record=capacity(centered(D[n],L),ov,r,a)
            out.append(record)
            print(n,r,a,record['max_cap'],flush=True)
            (args.out/'outliers.json').write_text(json.dumps(out,separators=(',',':'))+'\n')
    finally:ov.close()

if __name__=='__main__':main()
