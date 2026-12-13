"""Re-entrant shoulders around analytic n52 material, without rigid row phases."""
import argparse,ctypes as C,hashlib,itertools,json,math
from pathlib import Path
import numpy as np
from scipy.spatial import ConvexHull,cKDTree
from ..ultra_190_y.aperture import Aperture,ring,rectangle
from ..ultra_318.strike import V20,verts,hv,intra,sat_pairs,validate,fold
from .crossweave import graph

PAD=7e-7
ANGLES=(0,12,-12,22,-22,30,-30,37,-37,43,-43,45)
BOXES=(7.99995,7.98)
REGIONS=('paired_across','two_shoulders','hinged_hourglass','corner_exchange')
DEGREES=(-7.35,-3.15,0.,2.8,5.75)

def analytic52(L,degrees,phase):
    u=np.sqrt(.5);W=7+u
    left=[(.5+i,W-.5-j,0.) for j in range(6) for i in range(6-j)]
    right=[(W-.5-j,.5+i,0.) for j in range(6) for i in range(6-j)]
    corn=[(.5,.5,0.),(W-.5,W-.5,0.)]
    x=3.5+u*np.arange(-3,5)
    P=np.array(left+right+corn+[(a,a,np.pi/4) for a in x])
    tau=np.deg2rad(degrees);co,si=np.cos(tau),np.sin(tau)
    P[:,:2]=(P[:,:2]-W/2)@np.array([[co,si],[-si,co]])*(1+3e-7)+L/2
    P[:,2]+=tau
    V=verts(P).reshape(-1,2)
    P[:,:2]+=.5*(L-V.max(axis=0)-V.min(axis=0))
    V=verts(P).reshape(-1,2); slack=np.minimum(V.min(axis=0),L-V.max(axis=0))
    if min(slack)<PAD:return None
    P[:,:2]+=slack*np.asarray(phase)
    assert intra(P)>2e-8
    return P

def shape_mask(P,L,region,span,k):
    X,Y=(P[:,:2]-L/2).T
    v=(X-Y)/np.sqrt(2.);u=(X+Y)/np.sqrt(2.)
    if region=='paired_across':
        m1=((u+.5*k)/1.75)**2+((v-1.42)/(span+.06*k))**2
        m2=((u-.5*k)/1.75)**2+((v+1.42)/(span-.06*k))**2
        return (m1<1.)|(m2<1.)
    if region=='two_shoulders':
        m1=((u+span)/1.38)**2+((v-(.43+.2*k))/2.15)**2
        m2=((u-span)/1.38)**2+((v+(.43+.2*k))/2.15)**2
        return (m1<1.)|(m2<1.)
    if region=='hinged_hourglass':
        d=np.minimum(abs(v+.64*u-.34*k),abs(v-.64*u-.34*k))
        return (d<1.38)&(abs(u)<span+1.30)
    if region=='corner_exchange':
        a=abs(u)-span-.95
        return (abs(v-.21*k)<1.86)&(a+.35*abs(v)>0.)
    raise ValueError(region)

def fixed_angles(ov,P,L,angles):
    V=verts(P)
    rows=[]
    for a0 in angles:
        a=np.deg2rad(a0)
        h=.5*(abs(np.cos(a))+abs(np.sin(a)))+PAD
        U=ov.poly(rectangle(h,h,L-h,L-h))
        kernel=verts(np.array([[0,0,a]]))[0]*(1+3*PAD)
        points=(V[:,:,None,:]+kernel[None,None,:,:]).reshape(-1,16,2)
        obs=[q[ConvexHull(q).vertices] for q in points]
        rr=ov.decode('MULTIPOLYGON('+','.join('('+ring(y)+')' for y in obs)+')')
        G=ov.union(ov.h,rr);A=ov.difference(ov.h,U,G)
        assert G and A
        try:
            candidate=[]
            for g in ov.polygons(A):
                s=ov.point(ov.h,g)
                x=C.c_double();y=C.c_double()
                assert ov.x(ov.h,s,C.byref(x))==1 and ov.y(ov.h,s,C.byref(y))==1
                ov.free(ov.h,s)
                p=np.array([x.value,y.value]);candidate.append(p)
                for E in ov.rings(g):
                    z=np.asarray(E)
                    candidate.extend(z[:-1])
                    candidate.extend(.5*(z[:-1]+z[1:]))
                    candidate.extend(.22*p+.78*z[:-1])
                x0,y0,x1,y1=ov.coords(g)
                Z=np.array(list(itertools.product(np.arange(x0,x1,.205),
                                                  np.arange(y0,y1,.205))))
                if len(Z):candidate.extend(Z)
            if candidate:
                q=np.c_[np.array(candidate),np.full(len(candidate),a)]
                valid=(graph(P,q)>PAD*.2).all(axis=0)
                v=hv(q)
                valid&=(q[:,:2]>=v[:,None]+PAD*.9).all(axis=1)&(q[:,:2]<=L-v[:,None]-PAD*.9).all(axis=1)
                q=q[valid];_,i=np.unique(q.round(5),axis=0,return_index=True)
                rows.append(q[np.sort(i)])
        finally:
            for ptr in (A,G,rr,U):ov.free(ov.h,ptr)
    return np.concatenate(rows) if len(rows) else np.empty((0,3))

def choose(P,plant,Q,L,tag,tries=220):
    Q=np.r_[plant,Q]
    _,keep=np.unique(Q.round(6),axis=0,return_index=True)
    Q=Q[np.sort(keep)]
    k=len(plant);assert np.max(np.abs(Q[:k]-plant))<1e-10
    tree=cKDTree(Q[:,:2])
    ij=tree.query_pairs(np.sqrt(2.)+PAD,output_type='ndarray')
    i,j=ij.T;real=sat_pairs(Q,Q,i,j)<PAD*.2
    i,j=i[real],j[real]
    n=len(Q)
    E=np.eye(n,dtype=bool);E[i,j]=True;E[j,i]=True
    assert np.sum(E[:k,:k])==k
    best=list(range(k));wins=[]
    degree=E.sum(axis=1,dtype=float)
    a=np.abs(fold(Q[:,2]))
    rng=np.random.default_rng(tag)
    for it in range(tries):
        score=degree+rng.uniform(-15.,15.,n)-(.20 if it%3 else -.28)*a*degree
        ok=np.ones(n,dtype=bool);S=[]
        if it%4:
            order=np.array(best);nrel=min(len(order),2+it%7)
            focus=int(rng.choice(order));t=np.linalg.norm(Q[order,:2]-Q[focus,:2],axis=1)
            priority=t+rng.uniform(0.,2.1,len(t))
            for j in order[np.argsort(priority)[nrel:]]:
                ok[E[j]]=False;S.append(int(j))
        for j in np.argsort(score):
            if ok[j]:
                S.append(int(j));ok[E[j]]=False
        if len(S)>len(best):
            best=S;wins.append((it,len(S)))
    # Exact feasible improvement moves, 1 -> 2, no overlap repair.
    for _ in range(22):
        A=E[:,best];r=A.sum(axis=1);extended=False
        for j,s in enumerate(best):
            U=np.flatnonzero((r==1)&A[:,j]&(np.arange(n)!=s))
            if len(U)<2:continue
            m=np.argwhere(np.triu(~E[np.ix_(U,U)],1))
            if len(m):
                a,b=m[0];best[j]=int(U[a]);best.append(int(U[b]))
                extended=True;break
        if not extended:break
    R=np.r_[P,Q[best]]
    assert intra(R)>2e-8
    return R,dict(pool=len(Q),missing_labels=k,new_parts=int(np.sum(np.array(best)>=k)),wins=wins)

def main():
    a=argparse.ArgumentParser(description=__doc__);a.add_argument('out',type=Path);args=a.parse_args();out=args.out
    out.mkdir(exist_ok=True,parents=True)
    assert hashlib.sha256(Path('autoresearch/common/official_v20.ipynb').read_bytes()).hexdigest()==V20
    ov=Aperture();result=[]
    try:
        for L in BOXES:
            A=[];best=None;rec=None
            tags=list(itertools.product(range(len(REGIONS)),(.95,1.35,1.70),(-1,1),
                                        range(len(DEGREES)),((0.,0.),(.85,-.8),(-.74,-.35))))
            g=np.random.default_rng(8558)
            valid=[]
            for t in tags:
                R=analytic52(L,DEGREES[t[3]],t[4])
                if R is not None:valid.append((t,R))
            tags=[valid[k] for k in g.permutation(len(valid))[:54]]
            for it,(tag,R) in enumerate(tags):
                keep=~shape_mask(R,L,REGIONS[tag[0]],tag[1],tag[2])
                P=R[keep];plant=R[~keep]
                if not 6<=len(plant)<=24:continue
                Q=fixed_angles(ov,P,L,ANGLES)
                H,r=choose(P,plant,Q,L,8670+it)
                r.update(tag=tag,n=len(H),tilted=int(np.sum(fold(H[:,2])>1e-6)),
                         side=float(np.ptp(verts(H).reshape(-1,2),axis=0).max()))
                A.append(r)
                if best is None or len(H)>len(best) or (len(H)==len(best) and r['side']<rec['side']):
                    best=H;rec=r
                    a0=validate(out,H,len(H),L)
                    print('best',L,it,r,a0['side'],flush=True)
                if (it+1)%10==0:print('step',L,it,len(H),r['pool'],flush=True)
            result.append(dict(width=L,results=A,max_real=len(best),best=rec,witness=a0))
            (out/'report.json').write_text(json.dumps(result,separators=(',',':'))+'\n')
    finally:ov.close()

if __name__=='__main__':main()
