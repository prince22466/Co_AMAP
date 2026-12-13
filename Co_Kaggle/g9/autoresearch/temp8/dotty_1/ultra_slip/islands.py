"""Independently deformable multi-bearing islands, with rigorous crossed slips and exact row interval refill."""
import argparse,itertools,json,math,time
from pathlib import Path
import numpy as np
from scipy.optimize import linprog
from scipy.sparse import coo_matrix
from scipy.spatial import ConvexHull
from ..ultra_exchange.multi_exchange import gate
from ..vacancy_relax import check, repair_uniform
from ..ultra_transfer.line_budget import threshold
S=Path(__file__).parent
PAD=6e-8
BL=np.array([[1.,0.],[-1.,0.],[0.,1.],[0.,-1.]])
def rot(a):
    s,c=math.sin(a),math.cos(a)
    return np.array([[c,s],[-s,c]])
def poly(A,b):
    i,j=np.triu_indices(len(A),1)
    K=np.stack((A[i],A[j]),axis=1)
    m=np.abs(np.linalg.det(K))>1e-10
    q=np.linalg.solve(K[m],np.c_[b[i[m]],b[j[m]]][...,None])[...,0]
    return q[np.max(q@A.T-b,axis=1)<4e-9]
def power_sections(anchors,weights,L,inset):
    domains=[]
    for i,a in enumerate(anchors):
        M=[*BL];bb=[L/2-inset]*4
        for j,b in enumerate(anchors):
            if i==j:continue
            u=b-a
            r=np.linalg.norm(u)
            M.append(u/r)
            bb.append((np.dot(b,b)-np.dot(a,a)+weights[i]-weights[j])/(2*r))
        M=np.array(M);bb=np.array(bb)
        v=poly(M,bb)
        if len(v)<3:return None
        domains.append((M,bb,v.mean(axis=0)))
    return domains
def fit(A,B,ref,ij,a,mobility,shift):
    if not len(ij):return None
    R=rot(a);u,v=R
    n=len(ij);i,j=ij.T
    i-=i.min();j-=j.min()
    ii,invI=np.unique(i,return_inverse=True)
    jj,invJ=np.unique(j,return_inverse=True)
    ni=len(ii);nj=len(jj);K=len(A)
    dim=2+ni+nj+1;beta=dim-1
    leg=ij@R
    # Nominal coordinates can be anonymously recentered; LP ref is simply
    # an initial local origin, not a rigid predetermined island translation.
    leg-=leg.mean(axis=0)
    leg+=ref
    r=np.arange(n*K);rr=np.repeat(r,5)
    ii0=np.repeat(invI,K);jj0=np.repeat(invJ,K)
    cols=np.c_[np.zeros(len(r),int),np.ones(len(r),int),2+jj0,2+nj+ii0,np.full(len(r),beta)]
    coef=np.c_[np.tile(A,(n,1)),np.tile(A@u,n),np.tile(A@v,n),np.ones(len(r))]
    wall=.5*np.sum(abs(A@R.T),axis=1)
    d=(B-wall-PAD-leg@A.T).ravel()
    parts=[d];rs=[rr];cs=[cols.ravel()];vs=[coef.ravel()]
    if nj>1:
        row=np.arange(nj-1)
        rs.append(np.repeat(n*K+row,2));cs.append(np.c_[2+row,3+row].ravel());vs.append(np.tile([1.,-1.],nj-1));parts.append(np.zeros(nj-1))
    if ni>1:
        row=np.arange(ni-1)
        rs.append(np.repeat(n*K+(nj-1)+row,2));cs.append(np.c_[2+nj+row,3+nj+row].ravel());vs.append(np.tile([-1.,1.],ni-1));parts.append(np.zeros(ni-1))
    RHS=np.concatenate(parts)
    M=coo_matrix((np.concatenate(vs),(np.concatenate(rs),np.concatenate(cs))),shape=(len(RHS),dim)).tocsc()
    lim=[(-shift,shift)]*2+[(-mobility,mobility)]*(ni+nj)+[(None,None)]
    lim[2+nj//2]=(0.,0.);lim[2+nj+ni//2]=(0.,0.)
    c=np.zeros(dim);c[-1]=-1.
    s=linprog(c,A_ub=M,b_ub=RHS,bounds=lim,method='highs',options={'primal_feasibility_tolerance':1e-9})
    if not s.success or s.x[-1]<-5e-9:return None
    a0=s.x[2:2+nj];a1=s.x[2+nj:beta]
    out=leg+s.x[:2]+a0[invJ,None]*u+a1[invI,None]*v
    return np.c_[out,np.full(n,a)],dict(slack=float(s.x[-1]),u_range=float(np.ptp(a0)),v_range=float(np.ptp(a1)),occ=len(out))
def island(cell,a,phase,mobility):
    A,B,c=cell;a=float(a)
    K=21
    ij=np.array(list(itertools.product(range(-K,K+1),repeat=2)),dtype=int)
    theta=rot(a);ref=c+np.asarray(phase)@theta
    xy=ij@theta+ref
    W=.5*np.sum(abs(A@theta.T),axis=1)
    slack=np.min(B-W-xy@A.T,axis=1)
    ii=np.argsort(-slack)
    maxnum=int(sum(slack>-1.9))
    lower=int(sum(slack>=PAD+2e-8))
    # Fit the dense interior then try adding individually ranked boundary teeth.
    m=max(1,lower)
    best=None;gshape=None
    for _ in range(10):
        pts=ij[ii[:m]]
        fit0=fit(A,B,np.mean(xy[ii[:m]],axis=0),pts.copy(),a,mobility,.75)
        if fit0 is not None:best=fit0;gshape=ii[:m].tolist();break
        m-=1
        if m<=0:break
    if best is None:return None
    for j in ii[m:min(maxnum,m+34)]:
        new=[*gshape,int(j)]
        p=fit(A,B,xy[new].mean(axis=0),ij[new].copy(),a,mobility,.75)
        if p is not None:best=p;gshape=new
    meta=best[1]|dict(anchor=c.tolist(),angle=a,phase=list(phase),nominal=lower)
    return best[0],meta

def obstacles(p):
    xy=p[:,:2];a=p[:,2]
    c,s=np.cos(a),np.sin(a)
    R=np.stack((np.c_[c,s],np.c_[-s,c]),axis=1)
    F=np.concatenate((np.broadcast_to(BL,(len(p),4,2)),R,-R),axis=1)
    support=.5*(abs(F).sum(axis=2)+abs(np.einsum('nik,njk->nij',F,R)).sum(axis=2))
    H=support+np.einsum('nki,ni->nk',F,xy)+PAD
    return F,H
def active_row(y,F,H,lo,hi):
    T=H-F[:,:,1]*y
    nx=F[:,:,0]
    p1=np.where(nx>1e-11,nx,1.);p2=np.where(nx<-1e-11,nx,-1.)
    a=np.max(np.where(nx<-1e-11,T/p2,-np.inf),axis=1)
    b=np.min(np.where(nx>1e-11,T/p1,np.inf),axis=1)
    ok=np.all((abs(nx)>1e-11)|(T>0.),axis=1)&(a<b)&(a<hi)&(b>lo)
    # Do not clip right obstacle endpoints to hi before sweeping: hi might
    # be strictly inside the original obstacle, not a legal right endpoint.
    a=a[ok];b=b[ok]
    r=np.argsort(a)
    free=[]
    last=lo
    for i in r:
        if a[i]>last:free.append((last,min(hi,a[i])))
        last=max(last,b[i])
        if last>hi:break
    if last<=hi:free.append((last,hi))
    # Earliest feasible position is optimal with free continuous x locations.
    pts=[];x=-np.inf
    for a,b in free:
        z=max(a,x+1+PAD)
        while z<=b+1e-12:
            pts.append(z);x=z;z+=1+PAD
    return pts
def refill(p,L,spec,axis):
    if axis:p=p[:,[1,0,2]].copy();p[:,2]*=-1
    F,H=obstacles(p)
    low=-L/2+.5;high=L/2-.5
    k=math.floor(L)
    ext=.5*(abs(np.cos(p[:,2]))+abs(np.sin(p[:,2])))+.5+PAD
    anchors=np.r_[np.linspace(low,high,15*k+1),p[:,1]-ext,p[:,1]+ext]
    anchors=anchors[(anchors>=low-1e-9)&(anchors<=high+1e-9)]
    anchors=np.unique(np.round(np.clip(anchors,low,high),11))
    sections=[(low,high)] if spec is None else [(low,spec-.50000004),(spec+.50000004,high)]
    P=[]
    for l,r in sections:
        if min(r-l,L-1)<0:continue
        rows=[active_row(y,F,H,l,r) for y in anchors]
        d=np.array([len(q) for q in rows])
        prev=np.searchsorted(anchors,anchors-1-PAD,side='right')-1
        val=np.zeros(len(d)+1,int);take=np.zeros(len(d),bool)
        for i in range(len(d)):
            a=val[prev[i]+1]+d[i]
            if a>val[i]:val[i+1]=a;take[i]=True
            else:val[i+1]=val[i]
        t=len(d)-1
        while t>=0:
            if take[t]:
                P.extend([[x,anchors[t],0.] for x in rows[t]]);t=prev[t]
            else:t-=1
    q=np.asarray(P,dtype=float).reshape(-1,3)
    if axis:q=q[:,[1,0,2]]
    return q
def safety(P,fn,max_side=None):
    r,w=check(repair_uniform(P)[0]);assert r is not None,(len(P),w)
    assert max_side is None or w<=max_side+2e-6,(len(P),w,max_side)
    return dict(count=len(P),side=w,route=gate(fn,len(P),r))
def control(out):
    a=.24
    I=np.array(list(itertools.product(range(3),repeat=2)),dtype=int)
    # Construct explicit opposite monotone double-slip axes, enclose in its
    # exact convex hull, then recover a legal LP fit of all nine squares.
    p=I.astype(float)-1
    p[:,0]+=np.array([-.12,0,.13])[I[:,1]]
    p[:,1]+=np.array([.10,0.,-.12])[I[:,0]]
    p=p@rot(a);vv=np.array(list(itertools.product((-.5,.5),repeat=2)))@rot(a)
    E=np.array(ConvexHull((p[:,None,:]+vv[None,:,:]).reshape(-1,2)).equations)
    A,B=E[:,:2],-E[:,2]+2e-6
    m=fit(A,B,p.mean(axis=0),I.copy(),a,.40,.50)
    assert m is not None and m[1]['u_range']>.02 and m[1]['v_range']>.02,m
    r=safety(m[0],out/'slip_control9.csv')
    # Regression: an interval whose boundary is inside the blocker has no
    # legal endpoint. The original implementation incorrectly admitted hi.
    f0,h0=obstacles(np.asarray([[0.,0.,0.]]))
    assert active_row(0.,f0,h0,-.1,.1)==[]
    L=2+1/math.sqrt(2)+2e-6
    core=np.array([[0.,0.,np.pi/4]])
    q=refill(core,L,None,0)
    assert len(q)==4,len(q)
    r2=safety(np.r_[core,q],out/'refill_control5.csv',L)
    return dict(slip_refit=m[1],slip_control=r,refill_control=r2)
def proposal(L,trial):
    base=[
      [(-.26,-.10),(.24,-.08),(.01,.25)],
      [(-.24,-.17),(.21,-.19),(-.20,.20),(.22,.24)],
      [(-.24,0.),(.02,-.20),(.24,.06),(-.04,.24)],
      [(-.24,-.12),(.04,.0),(.27,.12),(-.025,.27)]]
    bearings=((22,-27,34),(14,-25,42,-31),(31,-19,26,-42),(21,-28,39,13))
    j=trial%4
    rng=np.random.default_rng(355648+trial)
    C=(np.array(base[j])+rng.uniform(-.041,.041,size=(len(base[j]),2)))*L
    w=rng.uniform(-.018,.018,len(C))*L**2
    a=np.radians(np.array(bearings[j])+rng.uniform(-3.,3.,len(C)))
    inset=(.75,1.7,2.4)[(trial//4)%3]
    D=power_sections(C,w,L,inset)
    phase=rng.uniform(-.5,.5,(len(C),2))
    return D,a,phase,inset
def main():
    a=argparse.ArgumentParser()
    a.add_argument('--out',required=True)
    a.add_argument('--trials',type=int,default=10)
    args=a.parse_args()
    o=Path(args.out);o.mkdir(parents=True,exist_ok=True)
    L=18.985;n=355
    R=dict(n=n,L=L,threshold=threshold(n,L),control=control(o),records=[],best={})
    print('positive',R['control']['slip_refit'],R['control']['refill_control']['side'],flush=True)
    for i in range(args.trials):
        D,aa,ph,inset=proposal(L,i)
        if D is None:continue
        for scheme,mob in (('slip',.48),('rigid',0.)):
            layout=[island(d,a0,phase,mob) for d,a0,phase in zip(D,aa,ph)]
            if any(f is None for f in layout):continue
            p=np.vstack([q[0] for q in layout])
            counts=[]
            b=(-1,None)
            for axis,s in itertools.product((0,1),(None,-1.0,.38,1.35)):
                q=refill(p,L,s,axis)
                cnt=len(p)+len(q);counts.append((axis,s,len(q),cnt))
                if cnt>b[0]:b=(cnt,q)
            rec=dict(trial=i,scheme=scheme,inset=inset,core=len(p),domains=[q[1] for q in layout],fill_counts=counts,total=b[0])
            rec['verification']=safety(np.r_[p,b[1]],o/f'verified_{i}_{scheme}.csv',L)
            print(i,scheme,'core',len(p),'count',b[0],rec['verification']['side'],flush=True)
            if scheme not in R['best'] or b[0]>R['best'][scheme]['count']:
                R['best'][scheme]=dict(count=b[0],trial=i,verification=safety(np.r_[p,b[1]],o/f'best_{scheme}.csv',L))
            if b[0]>=n:
                v=safety(np.r_[p,b[1]][:n],o/f'target_{i}_{scheme}.csv',L)
                rec['target_exact']=v
            R['records'].append(rec)
            (o/'receipt.json').write_text(json.dumps(R,indent=2))
if __name__=='__main__':main()
