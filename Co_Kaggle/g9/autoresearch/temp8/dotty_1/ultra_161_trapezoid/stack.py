"""Finite two-stack tapered seam changes around owned n155-157 material."""
import argparse,hashlib,itertools,json,math
from pathlib import Path
import numpy as np
from scipy.spatial import ConvexHull,cKDTree
from autoresearch.common.geometry import groups
from ..ultra_190_y.aperture import Aperture,rectangle,ring
from ..ultra_318.strike import V20,verts,hv,intra,sat_pairs,validate
from ..ultra_58_crop.crop import BASE

E=3e-7
PAD=8e-7
STRICT=12.99995
STRETCH=12.9626404
ANGLES=(0,90,-32,58,-27,63,-24,66,-20,70,-16,74,24,-66)

def axes(a):
    c,s=np.cos(a),np.sin(a)
    return np.array([[c,s],[-s,c]])

def stack_corner(k,a,ideal):
    w=.5*(k+(k-1)*(0. if ideal else PAD))
    return np.array([[-w,-.5],[-w,.5],[w,.5],[w,-.5]])@axes(a)

def geometry(ov,V,W,k,a,ideal):
    # Raise outer wall slightly and shrink the forbidden shapes for a
    # conservative ideal-stack upper. Reverse guards for legal witnesses.
    # This includes true equality contacts in the upper, even GEOS slivers.
    T=stack_corner(k,a,ideal)
    en=np.abs(T).max(axis=0)
    char=1. if ideal else -1.
    lo=W[:2]+en-char*E;hi=W[2:]-en+char*E
    if np.any(hi-lo<=1e-10):return np.empty((0,2))
    uv=V.mean(axis=1)
    Q=uv[:,None,:]+(V-uv[:,None,:])*(1.-char*2*E)
    rr=T*(1.-char*E)
    O=(Q[:,:,None,:]+rr[None,None,:,:]).reshape(len(Q),16,2)
    U=ov.poly(rectangle(lo[0],lo[1],hi[0],hi[1]))
    B=ov.decode('MULTIPOLYGON('+','.join('('+ring(x[ConvexHull(x).vertices])+')' for x in O)+')')
    G=ov.union(ov.h,B)
    A=ov.difference(ov.h,U,G)
    assert A
    points=[]
    try:
        for poly in ov.polygons(A):
            for r in ov.rings(poly):
                points.extend(r[:-1])
    finally:
        for p in (A,G,B,U):ov.free(ov.h,p)
    return np.asarray(points,dtype=float).reshape(-1,2)

def padrect(P,W):
    return min(np.min(verts(P).reshape(-1,2)-W[:2]),
               np.min(W[2:]-verts(P).reshape(-1,2)))

def pair_shift(a,b,C,D,i,j,ideal):
    Q=np.r_[axes(a),axes(b),-axes(a),-axes(b)]
    k=np.argmax(C@Q.T,axis=0);l=np.argmin(D@Q.T,axis=0)
    u=C[k];v=D[l]
    h=np.max(stack_corner(i,a,ideal)@Q.T,axis=0)+np.max(stack_corner(j,b,ideal)@Q.T,axis=0)
    gap=np.sum((u-v)*Q,axis=1)-h
    s=int(np.argmax(gap))
    return float(gap[s]),u[s],v[s]

def train(k,a,z):
    uv=axes(a)[0]
    A=z[None,:]+(np.arange(k)-.5*(k-1))[:,None]*(1+PAD)*uv[None,:]
    return np.c_[A,np.full(k,a)]

def make_case(ov,Q,W,angles,maxlength,target):
    V=verts(Q)
    keep=np.all(V.max(axis=1)>=W[None,:2]-2.*E,axis=1)&np.all(V.min(axis=1)<=W[None,2:]+2.*E,axis=1)
    V=V[keep]
    assert len(V)>0
    cache={};solves=0
    a=np.deg2rad(angles)
    def site(i,k,ideal=True):
        nonlocal solves
        key=(i,k,ideal)
        if key not in cache:
            cache[key]=geometry(ov,V,W,k,a[i],ideal)
            solves+=1
        return cache[key]
    limits=[]
    for i,ang in enumerate(a):
        u=axes(ang)
        extent=np.minimum.reduce(np.where(np.abs(u[0])>1e-9,
                         ((W[2:]-W[:2])-np.abs(u[1]))/np.maximum(np.abs(u[0]),1e-11),30.))
        hi=max(0,min(maxlength,int(np.floor(extent+8*E))))
        if hi<=0:
            limits.append(0);continue
        lo=0
        while hi>lo:
            mid=(hi+lo+1)//2
            if len(site(i,mid)):lo=mid
            else:hi=mid-1
        limits.append(lo)
    modes={};best={}
    for mode in ('parallel','mixed'):
        pairs=[(i,j) for i in range(len(a)) for j in range(i,len(a))
               if (i==j)==(mode=='parallel') and limits[i] and limits[j]]
        cands=[]
        for i,j in pairs:
            for k in range(1,limits[i]+1):
                for l in range(1,limits[j]+1):
                    if i==j and l>k:continue
                    cands.append((k+l,i,j,k,l))
        cands.sort(reverse=True)
        max_upper=max(limits);hits=0;rejections=0;support_near=0.;physical=None;records=[]
        # If no T+1 ideal pair exists, it avoids higher-cost lower witness
        # construction. Continue to locate highest physically measured count.
        ti=0;scans=0
        for n,i,j,k,l in cands:
            if physical is not None and n<len(physical):break
            ti+=1
            X,Y=site(i,k),site(j,l)
            if not len(X) or not len(Y):continue
            val,u,v=pair_shift(a[i],a[j],X,Y,k,l,True)
            if val < -4*E:
                rejections+=1
                continue
            max_upper=max(max_upper,n);hits+=1
            if n>=target:support_near=max(support_near,val)
            # Strictly guarded display candidate.
            CC,DD=site(i,k,False),site(j,l,False)
            if not len(CC) or not len(DD):continue
            g,u,v=pair_shift(a[i],a[j],CC,DD,k,l,False)
            if g<2*E:continue
            R=np.r_[train(k,a[i],u),train(l,a[j],v)]
            if intra(np.r_[Q,R])<2e-8 or padrect(R,W)<-1e-9:continue
            records.append(dict(n=n,lengths=[k,l],angles=[angles[i],angles[j]],solid_clearance=g,
                                solid_center=[u.tolist(),v.tolist()]))
            scans+=1
            if physical is None or n>len(physical):physical=R
        if physical is None:
            for i,k in sorted(enumerate(limits),key=lambda p:-p[1]):
                while k>0:
                    X=site(i,k,False)
                    if len(X):
                        R=train(k,a[i],X[0])
                        if intra(np.r_[Q,R])>2e-8 and padrect(R,W)>-1e-9:
                            if physical is None or len(R)>len(physical):physical=R
                            break
                    k-=1
        modes[mode]=dict(ideal_cap=max_upper,largest_physical=0 if physical is None else len(physical),
                         pairs_tested=ti,compatible_pairs=hits,strictly_rejected=rejections,
                         max_target_support=support_near,successful_event_examples=records[:12])
        if physical is not None:best[mode]=physical
    return modes,best,dict(support_geometry_calls=solves,incident_retained=len(V),individual_ideal_lengths=limits)

def center(P,L):
    Q=P.copy();V=verts(Q).reshape(-1,2)
    Q[:,:2]-=.5*(V.max(axis=0)+V.min(axis=0))
    # Keep untouched donor contacts robust through four parser routes.
    Q[:,:2]*=1+1.25e-7
    Q[:,:2]+=.5*L
    return Q

def open_area(V,keep,lo,hi):
    from ..ultra_92_shear.receipt import clip
    # verts gives clockwise polygons; clipping W counter-clockwise
    # inherently supports either orientation of its input subject.
    W=np.array([[lo[0],lo[1]],[hi[0],lo[1]],[hi[0],hi[1]],[lo[0],hi[1]]])
    x=V[keep]
    jj=np.all(x.max(axis=1)>lo[None,:],axis=1)&np.all(x.min(axis=1)<hi[None,:],axis=1)
    return float(np.prod(hi-lo)-sum(clip(u,W) for u in x[jj]))

def patch_samples(P,L,maxpatch):
    tilt=((P[:,2]+np.pi/4)%(np.pi/2)-np.pi/4)
    N=len(P)
    ti=np.abs(tilt)>.12
    d0=cKDTree(P[~ti,:2]).query(P[ti,:2],k=1)[0]
    ids=np.flatnonzero(ti)[d0<1.6]
    c0=np.deg2rad(float(np.median(np.rad2deg(tilt[ti]))))
    if abs(c0)<.1:c0=np.deg2rad(-24)
    V=verts(P);tagged=[]
    gain=min(P[:,0].min(),P[:,1].min())
    xys=P[:,:2]
    g=np.random.default_rng(60161)
    centers=np.r_[xys[ids],np.array(list(itertools.product((4.25,L-4.25),repeat=2)))]
    for q in centers:
        for a,b,w,e,f in itertools.product((c0,c0+np.pi/2,0.,np.pi/2),(1.20,1.55,1.86,2.26,2.65),(.67,.90,1.17),
                                            (-.28,.28),(0.,.26)):
            local=(xys-q)@axes(a).T
            u,v=local.T
            keep=(np.abs(v-f)<w)&(np.abs(u)<b+e*(v-f))
            ix=np.flatnonzero(keep)
            if not 4<=len(ix)<=10:continue
            rot=int(ti[ix].sum());upr=len(ix)-rot
            if rot==0 or upr==0:continue
            # Any retained square outside this global width invalidates
            # a local repair, so it must be paid out before preflight.
            R=V[~keep]
            if np.min(R)<E or np.max(R)>L-E:continue
            lo=np.maximum(E,V[ix].reshape(-1,2).min(axis=0)-.31)
            hi=np.minimum(L-E,V[ix].reshape(-1,2).max(axis=0)+.31)
            A=float(np.prod(hi-lo))
            if A<len(ix)+1:continue
            seam=np.min(abs(q[:,None]-np.array([4.25,L-4.25])[None,:]))
            score=1.26*min(rot,upr)-.30*abs(len(ix)-5)-0.07*A-.23*seam+float(g.uniform(0.,.90))
            tagged.append((score,tuple(map(int,ix)),lo,hi,float(a),[float(b),float(w),float(e),float(f)],q.tolist()))
    tagged.sort(key=lambda x:-x[0]);favorable=[]
    seen=set()
    for z in tagged:
        if z[1] in seen:continue
        seen.add(z[1]);held=np.ones(len(P),dtype=bool);held[list(z[1])]=False
        local=open_area(V,held,z[2],z[3])
        if local<len(z[1])+1-2e-7:continue
        favorable.append((z[0]+.9*min(3.,local-len(z[1])),*z[1:],local))
    favorable.sort(key=lambda q:-q[0])
    rows=[];freq={}
    for z in favorable:
        cnt=len(z[1])
        if freq.get(cnt,0)>=max(3,maxpatch//3):continue
        if any(len(set(z[1])^set(q[1]))<2 for q in rows):continue
        rows.append(z);freq[cnt]=freq.get(cnt,0)+1
        if len(rows)>=maxpatch:break
    return rows

def positive(out,ov):
    W=np.array([.01,.01,4.15,3.10])
    W[2:]=[4.13,3.12]
    P=np.array([[.54+i*1.00015,.54+j*1.00015,0.] for i in (1,2,3) for j in (0,1)])
    D,Q,F=make_case(ov,P,W,(0,90),5,6)
    assert max(g['largest_physical'] for g in D.values())>=6
    m=max(Q,key=lambda k:len(Q[k]));xx=np.r_[P,Q[m]]
    r=validate(out,xx,len(xx),4.15)
    return dict(control=r,modes=D,info=F)

def main():
    a=argparse.ArgumentParser(description=__doc__);a.add_argument('out',type=Path);a.add_argument('--patches',type=int,default=22)
    args=a.parse_args();out=args.out;out.mkdir(exist_ok=True,parents=True)
    b=(Path('submissions/submission_13.csv') if Path('submissions/submission_13.csv').exists() else Path('submission_13.csv'))
    assert hashlib.sha256(b.read_bytes()).hexdigest()==BASE
    assert hashlib.sha256(Path('autoresearch/common/official_v20.ipynb').read_bytes()).hexdigest()==V20
    D={n:np.asarray(p,float) for n,p in groups(b) if n in (155,156,157)}
    ov=Aperture();R=dict(official=V20,baseline=BASE,control=positive(out,ov),batches=[])
    try:
        todo=[(157,STRICT),(156,STRICT),(155,STRETCH)]
        for n,L in todo:
            P=center(D[n],L);cases=patch_samples(P,L,args.patches);A=[]
            data=dict(donor=n,width=L,windows=A,angled_profile=list(ANGLES),best=None)
            R['batches'].append(data)
            for x,(_,ids,lo,hi,deg,geometry_param,origin,local) in enumerate(cases):
                ids=list(ids);Q=np.delete(P,ids,axis=0);k=len(ids);W=np.r_[lo,hi]
                U,V,J=make_case(ov,Q,W,ANGLES,k+1,158-len(Q))
                a=dict(removed=ids,window=W.tolist(),axis_angle=deg,taper_geometry=geometry_param,
                       origin=origin,local_free_area=local,modes=U,info=J)
                for mode in V:
                    H=np.r_[Q,V[mode]]
                    if intra(H)<2e-8:continue
                    b0=verts(H).reshape(-1,2);side=float(np.ptp(b0,axis=0).max())
                    if data['best'] is None or len(H)>data['best']['n'] or len(H)==data['best']['n'] and side<data['best']['side']-1e-13:
                        b1=out/f'{n}_{x}_{mode}';b1.mkdir(exist_ok=True)
                        S=validate(b1,H,len(H),L)
                        S.update(mode=mode,patch=x,path=f'{b1.name}/{S["file"]}')
                        data['best']=S
                    U[mode]['physical_total']=len(H)
                    U[mode]['ideal_total']=len(Q)+U[mode]['ideal_cap']
                A.append(a)
                (out/'report.json').write_text(json.dumps(R,separators=(',',':'))+'\n')
                print(n,L,x,k,[(m,s['ideal_cap'],s['largest_physical']) for m,s in U.items()],flush=True)
                if data['best'] and data['best']['n']>=158:break
    finally:ov.close()

if __name__=='__main__':main()
