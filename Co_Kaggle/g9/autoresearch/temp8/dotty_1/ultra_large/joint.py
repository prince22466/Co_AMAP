"""Joint continuous marker-cell/SAT test for two physically disjoint unequal-bearing rectangular grains."""
import argparse, itertools, json, math
from fractions import Fraction
from pathlib import Path
import numpy as np
from .marker import grain,FAMILIES,pairfit,minmarkers
from .rational import setup
S=Path(__file__).parent
GUARD=3e-9
def spans(a,L):
    d=math.hypot(a['p'],a['q'])
    t=math.atan2(a['p'],a['q'])
    return (t,-t,t+math.pi/2,-t+math.pi/2)
def outfaces(theta):
    return np.array([[math.cos(theta),math.sin(theta)],[-math.sin(theta),math.cos(theta)]])
def segments(x,W,R):
    E=np.r_[-R,R,x-W,x+W]
    E=np.sort(E[(E>=-R-GUARD)&(E<=R+GUARD)])
    e=np.r_[True,np.diff(E)>2e-10];E=E[e]
    # Keep both open intervals (use midpoints for count, endpoints for
    # optimistic support) and zero-length cells at all boundary events.
    return np.r_[E,E[:-1]],np.r_[E,E[1:]],np.r_[E,(E[:-1]+E[1:])*.5]
def prof(a,t,L,cap):
    K=math.floor(L);Q=np.array([(i-(K-1)/2,j-(K-1)/2) for i in range(K) for j in range(K)],float)
    R=outfaces(t);c,s=R[0];m,n=a['m'],a['n']
    Z=Q@R.T
    X=L/2-.5*(m*abs(c)+n*abs(s))+GUARD
    Y=L/2-.5*(m*abs(s)+n*abs(c))+GUARD
    if X<0 or Y<0:return {}
    Us=np.abs(c)*X+np.abs(s)*Y
    Vs=np.abs(s)*X+np.abs(c)*Y
    lo,hi,mid=segments(Z[:,0],m/2,Us);Lo,Hi,Mid=segments(Z[:,1],n/2,Vs)
    u=abs(mid[:,None]-Z[None,:,0])<m/2-GUARD
    v=abs(Mid[:,None]-Z[None,:,1])<n/2-GUARD
    actual=u.astype(np.int16)@v.astype(np.int16).T
    # A generic infinitesimal phase can avoid all boundaries and preserve
    # interior markers, so the exact residue floor remains a lower bound.
    actual=np.maximum(actual,a['markers'])
    out={}
    U,inv,i,j=setup(c,s)
    for count in range(a['markers'],cap+1):
        a0,a1=np.where(actual==count)
        if not len(a0):continue
        B=np.c_[hi[a0],-lo[a0],Hi[a1],-Lo[a1],np.broadcast_to([X,X,Y,Y],(len(a0),4))]
        hit=[]
        for i0 in range(0,len(B),1000):
            b=B[i0:i0+1000]
            bs=np.stack((b[:,i],b[:,j]),axis=-1)
            pts=np.einsum('vij,cvj->cvi',inv,bs)
            ok=(pts@U.T-b[:,None,:]).max(axis=2)<=GUARD
            if np.any(ok):hit.append(pts[ok]@R)
        if hit:
           out[count]=np.unique(np.round(np.concatenate(hit),11),axis=0)
    return out
def rectorientations(a,b,L,directions=None):
    # Square reflections/quarter turns let first grain be fixed at its
    # positive fundamental angle; both relative signs/axis exchanges remain.
    t0=spans(a,L)[0]
    RA=outfaces(t0)
    for t1 in spans(b,L):
        RB=outfaces(t1)
        Dx=L/2-np.abs(RA.T)@np.array([a['m']/2,a['n']/2])
        Dy=L/2-np.abs(RB.T)@np.array([b['m']/2,b['n']/2])
        if min(np.r_[Dx,Dy])<-GUARD:continue
        ori=np.r_[RA,RB,-RA,-RB]
        width=.5*(abs(ori@RA.T)@np.array([a['m'],a['n']])+abs(ori@RB.T)@np.array([b['m'],b['n']]))
        maybe=(abs(ori)@(Dx+Dy))>=width-GUARD
        if np.any(maybe):yield t0,t1,ori[maybe],width[maybe]
def get(P,a,b,L,M):
    best=[]
    for t0,t1,axis,limits in rectorientations(a,b,L):
        def cached(g,t,T):
            h=(g['m'],g['n'],g['p'],g['q'],t)
            if h not in P or P[h][0]<T:P[h]=(T,prof(g,t,L,T))
            return P[h][1]
        A=cached(a,t0,M-b['markers'])
        B=cached(b,t1,M-a['markers'])
        for u,w in A.items():
            Va=-w@axis.T;iy=np.argmax(Va,axis=0);ha=Va[iy,np.arange(len(axis))]
            for v,z in B.items():
                if u+v>M:continue
                Vb=z@axis.T;iz=np.argmax(Vb,axis=0);hb=Vb[iz,np.arange(len(axis))]
                reach=ha+hb-limits
                ia=int(np.argmax(reach));slack=reach[ia]
                if slack>=-4e-9:
                    best.append(dict(marker_sum=u+v,angular=[t0,t1],centerA=w[iy[ia]].tolist(),centerB=z[iz[ia]].tolist(),normal=axis[ia].tolist(),solid_separation=float(slack)))
    return sorted(best,key=lambda q:(q['marker_sum'],-q['solid_separation']))
def scan(n,L):
    K=math.floor(L)
    shapes=[z for p,q in FAMILIES for m in range(1,math.floor(L*math.hypot(p,q)/q)+1) for k in range(1,m+1) if (z:=grain(Fraction(str(L)),m,k,p,q)) and z['credit']>0]
    shapes.sort(key=lambda z:-z['credit'])
    total=0;geometric=0;P={};passed=[];max_count=0;sl=[]
    for i,a in enumerate(shapes):
        if K*K+2*a['credit']<n:break
        for b in shapes[i:]:
            if K*K+a['credit']+b['credit']<n:break
            if a['p']*b['q']==b['p']*a['q'] or a['area']+b['area']>n:continue
            total+=1
            if not pairfit(a,b,L):continue
            geometric+=1
            M=K*K+a['area']+b['area']-n
            traces=get(P,a,b,L,M)
            if traces:
                cap=K*K+a['area']+b['area']-traces[0]['marker_sum']
                max_count=max(max_count,cap)
                passed.append(dict(a=a,b=b,cap=cap,best=traces[0],cases=len(traces)))
                if traces[0]['solid_separation']>=1e-6:sl.append(traces[0]['solid_separation'])
    return dict(n=n,L=L,independent_marker_pairs=total,physically_coexisting_grains=geometric,cached_profiles=len(P),phase_compatible_count=len(passed),refined_upper_at_target=max(n-1,max_count),positive_slack_cases=len(sl),surviving=sorted(passed,key=lambda r:-r['cap']))
def main():
    a=argparse.ArgumentParser()
    a.add_argument('--out',required=True)
    arg=a.parse_args()
    o=Path(arg.out)
    # Profile formula checked at a displaced diagonal fixture: count 0
    # interior lattice markers and contain one allowable center near origin.
    z=prof(grain(Fraction('2.70711'),1,1,1,1),math.pi/4,2.70711,0)
    assert 0 in z
    out=[]
    for n,L in ((344,18.99072),(345,18.988),(384,19.988),(309,17.988)):
        r=scan(n,L)
        out.append(r)
        print({k:v for k,v in r.items() if k!='surviving'},flush=True)
        o.write_text(json.dumps(out,indent=2))
if __name__=='__main__':main()
