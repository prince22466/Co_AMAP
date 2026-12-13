"""Periodic phase-locked ladders at two unequal rotations. Select whole residue levels."""
import argparse, itertools, json, math
from pathlib import Path
import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import maximum_flow, breadth_first_order
from ..ultra_slip.islands import refill,safety
from autoresearch.common.geometry import bounds,side,groups,grid_side
S=Path(__file__).parent
P=4e-8
FAMILIES=(((1,8),(4,7)),((2,9),(6,7)),((1,12),(8,9)),((1,13),(7,11)),((1,18),(6,17)))
def h(t):return .5*(abs(math.cos(t))+abs(math.sin(t)))
def ladder(L,r,phase,interval,tag=None):
    p,q=r;D=p*p+q*q;d=math.sqrt(D)
    root=(q*pow(p,-1,D))%D
    angle=math.atan2(p,q);w=h(angle)+P
    lo=max(-L/2+w,interval[0]);hi=min(L/2-w,interval[1])
    v=np.arange(math.ceil(lo*d-phase-1e-10),math.floor(hi*d-phase+1e-10)+1,dtype=int)
    y=(v+phase)/d
    u=((root*v)%D)/d
    return np.c_[u,y,np.full(len(u),angle)]
def x_range(L,a,x,d):
    w=h(a)+P
    lo=np.ceil((-L/2+w-x)/d-1e-11).astype(int)
    hi=np.floor((L/2-w-x)/d+1e-11).astype(int)
    return lo,hi,np.maximum(0,hi-lo+1)
def collisions(A,B,margin=P):
    a=float(A[0,2]);b=float(B[0,2])
    dy=B[None,:,1]-A[:,None,1]
    E=(a,a+math.pi/2,b,b+math.pi/2)
    lo=np.full(dy.shape,-np.inf);hi=np.full(dy.shape,np.inf)
    ok=np.ones(dy.shape,bool)
    support=.5*(1+abs(math.cos(a-b))+abs(math.sin(a-b)))+margin
    for t in E:
        c,s=math.cos(t),math.sin(t)
        if abs(c)<1e-12:
            ok&=(abs(dy*s)<=support)
        else:
            x=(-support-s*dy)/c;y=(support-s*dy)/c
            lo=np.maximum(lo,np.minimum(x,y));hi=np.minimum(hi,np.maximum(x,y))
    ok&=(lo<hi)
    i,j=np.where(ok)
    return i,j,lo[i,j],hi[i,j]
def independent(wa,wb,i,j,poses=False):
    a,b=len(wa),len(wb)
    s=0;t=a+b+1
    w0=int(sum(wa)+sum(wb))+1
    i0=np.flatnonzero(wa>0);j0=np.flatnonzero(wb>0)
    k=(wa[i]>0)&(wb[j]>0);i,j=i[k],j[k]
    R=np.r_[np.zeros(len(i0),int),a+1+j0,i+1]
    C=np.r_[i0+1,np.full(len(j0),t),a+1+j]
    W=np.r_[wa[i0],wb[j0],np.full(len(i),w0)]
    P0=coo_matrix((W,(R,C)),shape=(t+1,t+1)).tocsr()
    f=maximum_flow(P0,s,t)
    count=w0-1-int(f.flow_value)
    if not poses:return count,None,None
    residual=P0-f.flow
    residual.data=(residual.data>0).astype(np.int32);residual.eliminate_zeros()
    rr=breadth_first_order(residual,0,directed=True,return_predecessors=False)
    A=np.isin(np.arange(a)+1,rr)&(wa>0)
    B=(~np.isin(np.arange(b)+a+1,rr))&(wb>0)
    assert sum(wa[A])+sum(wb[B])==count
    return count,A,B

def phase_events(L,A,B,d,eta):
    i,j,l,r=collisions(A,B)
    offs=B[j,0]-A[i,0]
    ca=(l-offs)%d;cb=(r-offs)%d
    w=h(float(B[0,2]))+P
    wal=np.r_[(-L/2+w-(B[:,0]+eta))%d,(L/2-w-(B[:,0]+eta))%d]
    v=np.sort(np.r_[0.,d,ca,cb,wal])
    E=v[np.r_[True,np.diff(v)>5e-10]]
    # Open interiors and exact event points; small support clearance is
    # already included so marginal arithmetic does not become an offer.
    return np.r_[E,(E[:-1]+E[1:])*.5],i,j,l,r

def select(L,A,B,d,eta,delta,i,j,l,r,mode,poses=False):
    xa=A[:,0]+eta;xb=B[:,0]+eta+delta
    la,ha,wa=x_range(L,float(A[0,2]),xa,d)
    lb,hb,wb=x_range(L,float(B[0,2]),xb,d)
    diff=xb[j]-xa[i]
    wrap=np.rint(diff/d).astype(int)
    dx=diff-wrap*d
    hit=(dx>l-1e-11)&(dx<r+1e-11)
    if mode=='in_window':
        hit &= ((lb[j]-ha[i])<=-wrap)&((-wrap)<=(hb[j]-la[i]))
    ny,A0,B0=independent(wa,wb,i[hit],j[hit],poses)
    if not poses:return ny,None,None
    p=[];sizes=[]
    for z,valid,lower,upper,x0 in ((A,A0,la,ha,xa),(B,B0,lb,hb,xb)):
        before=len(p)
        for t in np.flatnonzero(valid):
            for u in range(lower[t],upper[t]+1):p.append([x0[t]+u*d,z[t,1],z[t,2]])
        sizes.append(len(p)-before)
    assert len(p)==ny
    return ny,np.array(p),sizes

def test_controls(o):
    rng=np.random.default_rng(128383);diff=0
    for _ in range(72):
        wa=rng.integers(1,5,4);wb=rng.integers(1,5,3)
        i,j=np.where(rng.random((4,3))<.46)
        s,_,_=independent(wa,wb,i,j,True)
        best=max(sum(wa[t] for t in range(4) if (mask>>t)&1)+
                 sum(wb[t] for t in range(3) if (mask>>(4+t))&1) for mask in range(128)
                 if all(not ((mask>>a)&1 and (mask>>(4+b))&1) for a,b in zip(i,j)))
        diff=max(diff,abs(s-best))
    assert diff==0
    # These are genuine one-level rows of the two commensurate lattices:
    # pick equal origins and separated x offsets inside a length-3 square.
    r=((1,8),(4,7));d=math.sqrt(65);L=3.0
    A=np.array([[0.,0.,math.atan2(*r[0])]])
    B=np.array([[0.,0.,math.atan2(*r[1])]])
    ix,jx,l,u=collisions(A,B)
    counts=[]
    for delta in (0.,1.45):
        n,Q,k=select(L,A,B,d,-.725,delta,ix,jx,l,u,'periodic',True)
        counts.append(n)
    assert counts==[1,2],counts
    z=safety(Q,o/'two_bearing2.csv',L)
    core=np.array([[0.,0.,math.pi/4]]);H=2+1/math.sqrt(2)+2e-6
    end=refill(core,H,None,0)
    assert len(end)==4
    return dict(graph_bruteforce_checks=72,forced_collision_counts=counts,mixed_period_control=z,quincunx_cap=safety(np.r_[core,end],o/'quincunx_control5.csv',H))
def screen(L,trial,r,mode):
    d=math.hypot(*r[0]);assert abs(d-math.hypot(*r[1]))<1e-11
    # Predeclared finite vertical policies; exact longitudinal closure at
    # each. The two bands can interdigitate across the whole seam collar.
    seed=[(0.,0.35,0.,.5,1),(.20,.70,.5,.5,-1),(.14,1.20,.12,.43,1),(.27,.80,0.,.5,-1),
          (-.13,1.36,.34,.11,1),(.04,1.65,.42,.13,-1),(.32,1.5,.5,0,1),(.11,1.9,0,.0,-1)]
    s,w,u,v,sig=seed[trial]
    y=s*L;pres=(r[1][0]*sig,r[1][1])
    A=ladder(L,r[0],u,(-L/2,y+w));B=ladder(L,pres,v,(y-w,L/2))
    if not len(A) or not len(B):return None
    hw=h(float(A[0,2]))
    etas=[-L/2+hw+P,(d/2-L/2+hw+P)]
    best=(0,None)
    ct=0
    for eta in etas:
        events,i,j,lo,hi=phase_events(L,A,B,d,eta)
        for delta in events:
            c,_,_=select(L,A,B,d,eta,float(delta),i,j,lo,hi,mode)
            ct+=1
            if c>best[0]:best=(c,(eta,float(delta),i,j,lo,hi))
    c,g=best
    eta,delta,i,j,lo,hi=g
    cc,p,num=select(L,A,B,d,eta,delta,i,j,lo,hi,mode,True)
    R=dict(vertical_policy=trial,kind=mode,period=d,pair=[r[0],pres],event_probes=ct,crop_count=c,bearing_counts=num,x_phase=eta,relative_phase=delta)
    return R,p
def main():
    a=argparse.ArgumentParser()
    a.add_argument('--out',required=True)
    a.add_argument('--vertical',type=int,default=5)
    a.add_argument('--baseline',type=Path,default=Path('submissions/submission_13.csv'))
    arg=a.parse_args()
    o=Path(arg.out);o.mkdir(parents=True,exist_ok=True)
    B={n:grid_side(n) for n in range(1,1001)}
    for n,r in groups(arg.baseline):
        B[n]=min(B[n],side(bounds([tuple(map(float,x)) for x in r])))
    D=dict(control=test_controls(o),records=[],best={},offers=[])
    print('positive',D['control']['mixed_period_control']['side'],flush=True)
    for n,L,rats in ((90,9.993,FAMILIES[:4]),(384,19.988,FAMILIES)):
        pre=[];preview={}
        for pr in rats:
            for i in range(arg.vertical):
                for mode in ('periodic','in_window'):
                    got=screen(L,i,pr,mode)
                    if got is None:continue
                    rec,p=got
                    qc=rec['crop_count']
                    if min(rec['bearing_counts'])<2:continue
                    rec.update(n=n,L=L)
                    if mode not in preview or qc>preview[mode]:
                        preview[mode]=qc
                        print(n,mode,'strict',qc,'split',rec['bearing_counts'],'D=',rec['period']**2,flush=True)
                    pre.append((qc,p,rec))
                    D['records'].append(rec)
                    (o/'receipt.json').write_text(json.dumps(D,indent=2))
        for qc,p,rec in sorted(pre,key=lambda x:-x[0])[:16]:
            best=None
            for ax,sp in itertools.product((0,1),(None,-1.0,0.3,1.1)):
                q=refill(p,L,sp,ax)
                if best is None or len(q)>len(best):best=q
            p=np.r_[p,best]
            rec['with_boundary_cap']=len(p)
            a0=str(n)
            if a0 not in D['best'] or len(p)>D['best'][a0]['verification']['count']:
                v=safety(p,o/f'best{n}.csv',L)
                D['best'][a0]=dict(verification=v,recipe=rec)
                print(n,'constructive',len(p),v['side'],flush=True)
            if len(p)>=n:
                v=safety(p[:n],o/f'candidate{n}.csv',L)
                if v['side']<B[n]-1e-8:D['offers'].append(dict(n=n,verification=v,old=B[n]))
        (o/'receipt.json').write_text(json.dumps(D,indent=2))
if __name__=='__main__':main()
