"""Continuous TX+TY registration of a notched anisotropic core inside fixed upright shoulders."""
import argparse,ctypes as C,hashlib,itertools,json,math
from pathlib import Path
import numpy as np
from scipy.spatial import ConvexHull
from ..ultra_190_y.aperture import Aperture,ring,rectangle
from ..ultra_318.strike import V20,verts,hv,intra,validate
from .shoulders import EPS,PAD,PITCH,make,sources,AVOID

E=3e-7

class Shapes(Aperture):
    def __init__(self):
        super().__init__()
        p=C.c_void_p
        self.tri=self.bind('GEOSConstrainedDelaunayTriangulation_r',p,p,p)

def offset_rect(lo,hi):
    return rectangle(*np.r_[lo,hi])

def cut(ov,P,lo,hi,upper):
    # Relative translation domain of an upright entrant against one
    # fixed material shape. Both polygons erode for the necessary upper
    # and inflate for the independently verified physical lower.
    W=offset_rect(lo,hi);A=ov.poly(W)
    if not len(P):return A
    zz=1.-(3*E if upper else -3*E)
    V=verts(P);V=P[:,None,:2]+(V-P[:,None,:2])*zz
    z=.5*zz*np.array([[-1,-1],[-1,1],[1,1],[1,-1]])
    O=(V[:,:,None,:]+z[None,None,:,:]).reshape(len(P),-1,2)
    U=[q[ConvexHull(q).vertices] for q in O]
    B=ov.decode('MULTIPOLYGON('+','.join('('+ring(x)+')' for x in U)+')')
    D=ov.union(ov.h,B);F=ov.difference(ov.h,A,D)
    assert F
    for p in (A,B,D):ov.free(ov.h,p)
    return F

def sweep(ov,A,lo,hi):
    # (union triangles) + rectangular translation box. Constrained
    # triangulation respects the nonconvex boundary and all holes.
    T=ov.tri(ov.h,A)
    assert T
    Z=[]
    S=np.array(list(itertools.product(*zip(lo,hi))),float)
    try:
        for poly in ov.polygons(T):
            V=np.array(ov.rings(poly)[0][:-1],float)
            W=(V[:,None,:]+S[None,:,:]).reshape(-1,2)
            Z.append(W[ConvexHull(W).vertices])
    finally:ov.free(ov.h,T)
    if not Z:return ov.decode('POLYGON EMPTY'),0
    Q=ov.decode('MULTIPOLYGON('+','.join('('+ring(x)+')' for x in Z)+')')
    U=ov.union(ov.h,Q)
    assert U
    ov.free(ov.h,Q)
    return U,len(Z)

def choose_1(ov,X,F,L,d,upper):
    pad=(-E if upper else E)
    lo=np.full(2,-E if upper else 0.)
    hi=d+E if upper else d-E
    if np.any(hi-lo<1e-10):return None,dict(area=0.,triangles=0,cell_count=0)
    A=cut(ov,X,np.full(2,.5+pad)-hi,np.full(2,L-.5-pad)-lo,upper)
    B=cut(ov,F,np.full(2,.5+pad),np.full(2,L-.5-pad),upper)
    U,n=sweep(ov,A,lo,hi)
    G=ov.intersect(ov.h,B,U)
    assert G
    witness=None
    T=list(ov.polygons(G));area=ov.area(G)
    try:
        if not upper:
            for poly in T:
                x,y=point(ov,poly)
                v=np.array([x,y])
                E0=ov.poly(offset_rect(v-hi,v-lo))
                D=ov.intersect(ov.h,A,E0)
                assert D
                try:
                    for part in ov.polygons(D):
                        u=np.array(point(ov,part));t=v-u
                        P=X.copy();P[:,:2]+=t
                        Q=np.r_[P,F,[[x,y,0.]]]
                        V=verts(Q)
                        if V.min()>=0 and V.max()<=L and intra(Q)>2e-8:
                            witness=(Q,t.tolist(),v.tolist());break
                finally:ov.free(ov.h,D);ov.free(ov.h,E0)
                if witness is not None:break
        return witness,dict(area=area,triangles=n,cell_count=len(T))
    finally:
        for p in (A,B,U,G):ov.free(ov.h,p)

def point(ov,p):
    z=ov.point(ov.h,p);x=C.c_double();y=C.c_double()
    assert ov.x(ov.h,z,C.byref(x))==1 and ov.y(ov.h,z,C.byref(y))==1
    ov.free(ov.h,z)
    return x.value,y.value

def stack_more(ov,Q,L,count):
    P=Q.copy()
    for _ in range(count):
        A=cut(ov,P,np.full(2,.5+E),np.full(2,L-.5-E),False)
        found=False
        try:
            for z in ov.polygons(A):
                q=np.r_[point(ov,z),0.]
                H=np.r_[P,q[None,:]]
                W=verts(H)
                if intra(H)>2e-8 and W.min()>=0 and W.max()<=L:
                    P=H;found=True;break
        finally:ov.free(ov.h,A)
        if not found:break
    return P

def control(out,ov):
    L=3.10;u=3;r=t=1
    X=np.array([[.5+PAD,.5+PAD,0.],[.5+PAD+PITCH,.5+PAD,0.],[.5+PAD,.5+PAD+PITCH,0.]])
    F=np.array([[L-PITCH+.5,PAD+j*PITCH+.5,0.] for j in range(u)]+
               [[PAD+j*PITCH+.5,L-PITCH+.5,0.] for j in range(u-r)])
    d=np.array([L-PITCH,L-PITCH])-verts(X).reshape(-1,2).max(axis=0)
    hi,u=choose_1(ov,X,F,L,d,True);Q,m=choose_1(ov,X,F,L,d,False)
    assert Q is not None and u['area']>0
    v=validate(out,Q[0],len(Q[0]),L)
    C=np.r_[X,[[.5+PAD+PITCH,.5+PAD+PITCH,0.]]]
    _,k=choose_1(ov,C,F,L,d,True);assert k['area']==0.
    return dict(control=v,added=q_list(Q),positive=u,solid_control=k)

def q_list(Q):return dict(shift=Q[1],enter=Q[2])

def select(R,limit):
    all=[]
    for name in ('potential','potential_whole'):
        for k,r in R[name].items():
            for o in r:
                all.append(o|dict(arm=name))
    all.sort(key=lambda t:(-t['optimistic_gain']))
    C=[];freq={};types={}
    # Avoid allowing repeated frames of one tiny donor to dominate.
    for a0,b0 in ((0,37),(37,100),(100,220),(220,450),(450,1001)):
        z=0;seen=set()
        for o in all:
            n=o['destination']
            if not a0<=n<b0 or n in AVOID:continue
            key=(o['donor'],tuple(o['drop']),o['width'])
            sub=(o['arm'],key[0])
            if key in seen or freq.get(sub,0)>=3:continue
            freq[sub]=freq.get(sub,0)+1;seen.add(key);C.append(o);z+=1
            if z>=limit//5:break
    return C

def main():
    a=argparse.ArgumentParser(description=__doc__);a.add_argument('primary',type=Path);a.add_argument('out',type=Path)
    a.add_argument('--cases',type=int,default=40)
    args=a.parse_args();out=args.out;out.mkdir(exist_ok=True,parents=True)
    D,ref=sources();R=json.loads((args.primary/'report.json').read_text())
    ov=Shapes()
    try:
        T=dict(official=V20,control=control(out,ov),records=[],offers=[])
        for j,o in enumerate(select(R,args.cases)):
            X,F=make(o,D);L=o['width'];m=o['capacity'];r=o['right'];t=o['top']
            delta=np.array([L-r*PITCH,L-t*PITCH])-verts(X).reshape(-1,2).max(axis=0)
            _,upper=choose_1(ov,X,F,L,delta,True)
            row=dict(source=o,dx=delta.tolist(),upper=upper,observed=m)
            if upper['area']>1.e-14:
                Q,lower=choose_1(ov,X,F,L,delta,False)
                row['lower']=lower
                if Q is not None:
                    P=stack_more(ov,Q[0],L,2)
                    row.update(observed=len(P),shift=Q[1],entry=Q[2])
                    if len(P) not in AVOID:
                        key=out/f'{j}_{len(P)}';key.mkdir(exist_ok=True)
                        v=validate(key,P,len(P),L)
                        row['witness']=v
                        uplift=float((ref[len(P)]-v['side'])/np.sqrt(len(P)))
                        if uplift>1e-8:
                            row['gain']=uplift;T['offers'].append(dict(n=len(P),gain=uplift,report=v))
            T['records'].append(row)
            (out/'report.json').write_text(json.dumps(T,separators=(',',':'))+'\n')
            print(j,o['arm'],o['donor'],o['drop'],o['destination'],m,upper['area'],row['observed'],flush=True)
    finally:ov.close()

if __name__=='__main__':main()
