"""Integer outer filter for two free entrants, including through donor width."""
from common import *
import numpy as np
δ=pt('.135')
r=pt('.015')
def signed(i,j):
    x,y,a=Q[i];u,v,b=Q[j]
    assert sm(abs(a-b),pi2/2) or big(abs(a-b),pi2/2)
    h=pt('.5')+minext(abs(a-b),2*r)
    out={}
    for l,t in enumerate((a,b)):
        c,s=cs(t)
        for k,(g,h1) in enumerate(((c,s),(-s,c),(-c,-s),(s,-c))):
            rx,ry=u-x,v-y
            # Nominal inward half-plane, never ruling out equality.
            tgt=h-r*(abs(g*ry-h1*rx)+2*δ*norm(g,h1))-g*rx-h1*ry
            if not big(tgt,2*δ*norm(g,h1)):
                out[4*l+k]=g,h1,tgt
    assert out
    return out

M=10**6
D=135000
W=17793642
def fl(x):return x.l*M//K
def ce(x):return -((-x.h*M)//K)
def rep(t):
 a,b=cs(t)
 assert ce(a)-fl(a)<=2 and ce(b)-fl(b)<=2
 return fl(a),fl(b)
A=np.array([[fl(x),fl(y)]for x,y,t in Q],dtype=np.int64)
Z=np.array([[ce(x),ce(y)]for x,y,t in Q],dtype=np.int64)
G=np.array([rep(t) for x,y,t in Q],dtype=np.int64)
H=np.array([fl(minext(abs(t),r))for x,y,t in Q])
pq=np.argwhere(np.triu(np.sum((A[:,None,:]-A)**2,axis=2)<3*M*M,1))
V=np.zeros((len(pq),8,4),dtype=np.int64)
B=np.full((len(pq),8),2*M*M,dtype=np.int64)
for m,(i,j) in enumerate(pq):
 for k,(g,h,t) in signed(int(i),int(j)).items():
    V[m,k]=[-fl(g),-fl(h),fl(g),fl(h)]
    assert ce(g)-fl(g)<=2 and ce(h)-fl(h)<=2
    B[m,k]=t.l*M*M//K-8*D
cols=(2*pq[:,:,None]+np.arange(2)).reshape((-1,4))
divisor=np.where(V==0,1,V)
def prop(t):
    l=np.maximum(-D,-W//2+H[:,None]-Z).ravel()
    h=np.minimum(D,W//2-H[:,None]-A).ravel()
    omit=np.isin(pq,t).any(axis=1)
    for it in range(20):
        lo=l[cols][:,None,:];hi=h[cols][:,None,:]
        p=np.maximum(V*lo,V*hi)
        s=p.sum(axis=2)-B
        f=(s>=0)[:,:,None]
        assert np.all(omit|f.any(axis=1)[:,0])
        q=p-s[:,:,None]
        u=np.where(f,np.where(V>0,q//divisor,lo),5*M).min(axis=1)
        v=np.where(f,np.where(V<0,-((-q)//divisor),hi),-5*M).max(axis=1)
        u[omit]=-5*M;v[omit]=5*M
        a=l.copy();b=h.copy()
        np.maximum.at(l,cols,u)
        np.minimum.at(h,cols,v)
        assert np.all(h>=l)
        if np.array_equal(a,l) and np.array_equal(b,h):break
    return l.reshape((-1,2))+A,h.reshape((-1,2))+Z
def disk(P,d,j,L,U):
    ok=np.ones(len(P),dtype=bool)
    # First filter by exact inscribed disks only, then square guards.
    ok&=np.max(np.abs(P),axis=1)-d<=W//2-M//2
    for i in j:
        lo=P-d-U[i]
        hi=P+d-L[i]
        sub=np.flatnonzero(ok&(np.maximum(lo,-hi).max(axis=1)<1300000))
        if not len(sub):continue
        X=lo[sub];Y=hi[sub]
        # norm vet:
        far=np.where(np.maximum(-X,Y).max(axis=1)>1800000)[0]
        if len(far):continue
        a,b=G[i]
        avail=np.zeros(len(sub),dtype=bool)
        for sx,sy in itertools.product((X,Y),repeat=2):
            x=sx[:,0];y=sy[:,1]
            u=np.maximum(0,np.abs(a*x+b*y)//M-492480)
            v=np.maximum(0,np.abs(a*y-b*x)//M-492480)
            avail|=u*u+v*v>=(M//2)**2
        ok[sub[~avail]]=False
    return P[ok]
quad=np.array([[-1,-1],[-1,1],[1,-1],[1,1]],dtype=np.int64)
def split(P,d):
    assert d%2==0
    return (P[:,None,:]+d//2*quad).reshape((-1,2)),d//2
def cover(t):
    L,U=prop(t);J=np.array([i for i in range(299)if i not in t])
    P=np.zeros((1,2),dtype=np.int64);d=8404992
    for k in range(9):
        P,d=split(P,d)
        if d>=420000:
            # same inscribed-disk guard, without bounding corner projections.
            ok=np.ones(len(P),dtype=bool)
            for i in J:
                dx=np.maximum(P+d-L[i],U[i]-P+d)
                ok&=(dx*dx).sum(axis=1)>=(M//2*2)**2
            P=P[ok]
        else:
            P=disk(P,d,J,L,U)
    # Assign every pocket to the nearest removed site as a partition only.
    ix=np.argmin(((P[:,None,:]-A[list(t)])**2).sum(axis=2),axis=1)
    out={}
    for k,i in enumerate(t):
        R=P[ix==k]
        assert len(R)>0 and np.abs(R-A[i]).max()<M
        out[i]=R
    return out,d,J,L,U
def diam(P,d):
    return int(np.max(np.sum((np.abs(P[:,None,:]-P)+2*d)**2,axis=2)))

@memo(None)
def angles(m):
    return np.array([rep(pi2*k/m)for k in range(-m//2,m//2)])
def projected(X,Y,a,b):
    # upper bound in 1e-6 units, common |delta coord|<=1.8
    u,v=X[:,0:1],X[:,1:2];s,t=Y[:,0:1],Y[:,1:2]
    def sup(a,b):
        return np.maximum(a*u,a*s)+np.maximum(b*v,b*t)
    return np.maximum.reduce([sup(a,b),sup(-b,a),sup(-a,-b),sup(b,-a)])//M+10
def sat(P,d,J,L,U,m):
    av=np.ones((len(P),m),dtype=bool)
    hu=M//2-((394000+m-1)//m)
    hv=492490
    u,v=angles(m).T
    for j in J:
        X=P-d-U[j];Y=P+d-L[j]
        ix=np.flatnonzero(av.any(axis=1)&(np.maximum(-X,Y).max(axis=1)<1800000))
        if not len(ix):continue
        X,Y=X[ix],Y[ix]
        a,b=G[j]
        cross=(np.abs(a*u+b*v)+np.abs(a*v-b*u))//M-20
        av[ix]&=((projected(X,Y,a,b)>=hv+hu*cross//M)|(projected(X,Y,u,v)>=hu+hv*cross//M))
    return P[av.any(axis=1)],av[av.any(axis=1)]
def thin(P,d,ctx):
    J,L,U=ctx
    counts=[]
    for m in (64,):
        r=((np.abs(P[:,None,:]-P)+2*d)**2).sum(axis=2)
        mx=int(r.max(initial=0))
        if mx<M*M:break
        P=P[(r>=M*M).any(axis=1)]
        k=len(P)
        P,av=sat(P,d,J,L,U,m)
        kept=len(P);a=diam(P,d)if len(P)>0 else 0
        counts.append([m,k,kept,mx,a])
        if a<M*M:break
        r=((np.abs(P[:,None,:]-P)+2*d)**2).sum(axis=2)
        x,y=np.where(np.triu(r>=M*M,1))
        n,b=angles(m).T
        X=P[x]-P[y]-2*d;Y=P[x]-P[y]+2*d
        Pmax=projected(X,Y,n,b)
        assert np.max(np.maximum(-X,Y))<=1800000
        h=M//2-((394000+m-1)//m)
        left=np.zeros(len(P),dtype=bool)
        for k,(i,j) in enumerate(zip(x,y)):
            I=av[i];Jj=av[j]
            t=(np.abs(n[I,None]*n[Jj]+b[I,None]*b[Jj])+np.abs(n[I,None]*b[Jj]-b[I,None]*n[Jj]))//M-20
            if (np.maximum(Pmax[k,I,None],Pmax[k,Jj])>=h+h*t//M).any():left[i]=left[j]=True
        counts[-1].extend([len(x),int(sum(left))])
        assert not left.any()
    return counts

def inspect(t):
    out,d,J,L,U=cover(t)
    record=[]
    for i,P in out.items():
        D2=diam(P,d)
        steps=thin(P,d,(J,L,U))
        assert not steps or (len(steps)==1 and steps[0][-1]==0)
        assert np.any((np.abs(P-A[i])<=d+1).all(axis=1))
        if i==296:
            # Positive paid return with center displaced by +.30 in y.
            assert np.any((np.abs(P-A[i]-[0,300000])<=d+4).all(axis=1))
        record.append(dict(site=i,cells=len(P),diam2=D2,steps=steps))
    return dict(drop=t,cells=sum(q['cells']for q in record),part=record)

