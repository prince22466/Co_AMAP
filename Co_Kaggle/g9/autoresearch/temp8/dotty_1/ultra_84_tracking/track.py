"""Co-moving exact-component upright chord budgets for S13's n84 band."""
from collections import Counter,deque
from pathlib import Path
import argparse,hashlib,itertools,json,math
import numpy as np
from scipy.sparse import csr_array
from scipy.sparse.csgraph import maximum_flow
from scipy.spatial import cKDTree
from autoresearch.common.geometry import groups
from ..ultra_318.strike import verts,validate,fold,sat_pairs,V20
from ..ultra_58_crossweave.receipt import audit as v20_audit
from ..ultra_58_crop.crop import BASE

L=9.692934799; STR=.999997; END=L-1-8*STR; EPS=2.e-7; SEARCH=47
TURN=.489;C,S=np.cos(TURN),np.sin(TURN)
U=np.array([C,S]);W=np.array([-S,C])
P0=np.unique(np.round(np.r_[np.arange(-.33,1.02,.005),END+np.arange(20)*.00035+.000005,
               1-np.arange(20)*.00035-.000005],13))

def band():
    P=np.asarray(next(x for n,x in groups(Path('submission_13.csv')) if n==84),float)
    v=verts(P).reshape(-1,2);P[:,:2]-=.5*(v.min(axis=0)+v.max(axis=0))-L/2
    i=np.flatnonzero(fold(P[:,2])>.25);G=P[i];X=G[:,:2]@U
    col=np.rint(X-.294).astype(int);cl=[]
    A,B=cKDTree(G[:,:2]).query_pairs(1.415,output_type='ndarray').T
    dz=sat_pairs(G,G,A,B);adj=[set() for _ in i]
    for a,b in zip(A[dz<3e-6],B[dz<3e-6]):adj[a].add(int(b));adj[b].add(int(a))
    for k in sorted(set(col)):
        Z=set(np.flatnonzero(col==k));T={min(Z)};old=set()
        while T:
            old|=T;T={v for u in T for v in adj[u] if v in Z and v not in old}
        cl.append(dict(bin=int(k),members=[int(i[x]) for x in sorted(Z)],contact_connected=old==Z,
                       local_u_range=[float(X[list(Z)].min()),float(X[list(Z)].max())]))
    return P,i,G,col,cl

def inner(G,col,selected,motion,tilt_guard):
    q=np.array(G);r=np.full((len(q),2),.5-EPS*5)
    if tilt_guard:r-=np.sqrt(2)*.00040+np.sqrt(.5)*np.deg2rad(.05)
    if selected is not None:
        a,b=motion;mid=(a+b)*.5;dev=(b-a)*.5;K=np.isin(col,selected);q[K,:2]+=mid*W
        u=q[K,2:3]
        dirs=np.c_[np.cos(u),np.sin(u)];perp=np.c_[-np.sin(u),np.cos(u)]
        r[K]-=dev*np.c_[abs(dirs@W),abs(perp@W)]
    return np.c_[q[:,:2],r,q[:,2]]

def segments(R,Z,axis):
    # Unbounded free gaps; world walls appear only after translation.
    J=[]
    for p in R:
        U0=np.array([[np.cos(p[4]),np.sin(p[4])],[-np.sin(p[4]),np.cos(p[4])]])
        d=(Z-p[axis])[:,None]*U0[:,axis][None,:];u=U0[:,1-axis]
        a=(-p[None,2:4]-d)/u[None,:];b=(p[None,2:4]-d)/u[None,:]
        lo=np.minimum(a,b).max(axis=1)+p[1-axis]+EPS
        hi=np.maximum(a,b).min(axis=1)+p[1-axis]-EPS
        J.append((lo,hi))
    Y=[]
    for i,x in enumerate(Z):
        K=sorted((float(a[i]),float(b[i])) for a,b in J if a[i]<b[i])
        p=-math.inf;G=[]
        for a,b in K:
            if a>p:G.append((float(x),p,a))
            p=max(b,p)
        G.append((float(x),p,math.inf));Y.append(G)
    return Y

class Atlas:
    def __init__(self,R,axis):
        self.R=R;self.axis=axis;self.extra={}
        Z=(P0[:,None]+STR*np.arange(9)[None,:]).ravel()
        D=segments(R,Z,axis);S=[sum(D[j*9:(j+1)*9],[]) for j in range(len(P0))]
        self.static=S
        self.Q=np.asarray(sum(S,[]),float)
        self.n=np.repeat(np.arange(len(S)),list(map(len,S)))
    def caps(self,a,b):
        l=self.Q[:,1];h=self.Q[:,2]
        width=np.minimum.reduce((h-l,h+b,L-l-a,np.full(len(l),L)))
        value=np.maximum(0,np.floor(width+EPS)).astype(int)
        return np.bincount(self.n,weights=value,minlength=len(P0))
    def gaps(self,p):
        i=np.searchsorted(P0,p)
        if i<len(P0) and P0[i]==p:return self.static[i]
        u=round(p,13)
        if u not in self.extra:self.extra[u]=sum(segments(self.R,u+STR*np.arange(9),self.axis),[])
        return self.extra[u]
    def best(self,a,b,c,d,limit=4):
        lo=END-a+3*EPS;hi=1-b-3*EPS
        if lo>=hi:return []
        C=self.caps(c,d)
        I=np.flatnonzero((P0>=lo)&(P0<=hi))
        Q=[(int(C[i]),float(P0[i]),None) for i in I]
        for p in (lo+.000001,lo+.0004,hi-.000001,hi-.0004,(lo+hi)*.5):
            p=round(p,13)
            if not lo<=p<=hi:continue
            R=cap_gap(self.gaps(p),c,d)
            Q.append((sum(x[3] for x in R),p,R))
        Q.sort(key=lambda q:(q[0],q[1]))
        return [(k,p,A if A is not None else cap_gap(self.gaps(p),c,d)) for k,p,A in Q[:limit]]

def cap_gap(X,c,d):
    U=[]
    for z,a,b in X:
        n=max(0,math.floor(min(L,b-a,b+d,L-a-c)+EPS))
        if n:U.append((z,a,b,n))
    return U

def flow(H,V):
    p=len(H);q=len(V);L0=p+q+2;T=L0-1
    C=np.zeros((L0,L0),np.int32)
    for i,(x,a,b,k) in enumerate(H):
        C[0,i+1]=k
        for j,(y,l,h,m) in enumerate(V):
            if a-EPS<=y<=b+EPS and l-EPS<=x<=h+EPS:C[i+1,p+j+1]=1
    for j,(_,_,_,k) in enumerate(V):C[p+j+1,T]=k
    return int(maximum_flow(csr_array(C),0,T).flow_value)

def cap(X,Y,lo,hi):
    A=X.best(lo[0],hi[0],lo[1],hi[1]);B=Y.best(lo[1],hi[1],lo[0],hi[0])
    if not A or not B:return 81,None
    if min(A[0][0],B[0][0])<SEARCH:
        return min(A[0][0],B[0][0]),(A[0][1],B[0][1],'unary')
    k,p,q=min((flow(C,D),a,b) for (_,a,C),(_,b,D) in itertools.product(A,B))
    return k,(p,q,'flow')

def tree(R,l,h,budget,stop=.003):
    A=Atlas(R,0);B=Atlas(R,1)
    Q=deque([(list(l),list(h))]);done=[];open_=[];seen=0
    while Q:
        a,b=Q.popleft();seen+=1
        z,x=cap(A,B,a,b)
        e=dict(lo=a,hi=b,cap=z,chosen=x)
        if z<SEARCH:done.append(e);continue
        d=np.subtract(b,a)
        if max(d)<=stop or seen+len(Q)+2>budget:open_.append(e);continue
        j=int(np.argmax(d));m=(a[j]+b[j])*.5;aa=a.copy();bb=b.copy()
        aa[j]=m;bb[j]=m
        Q.append((a,bb));Q.append((aa,b))
    area=lambda S:sum(np.prod(np.subtract(a['hi'],a['lo'])) for a in S)
    return dict(nodes=seen,closed=done,unresolved=open_,closed_area=area(done),unresolved_area=area(open_))

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('d',type=Path);o=p.parse_args();d=o.d
    def sha(v):return hashlib.sha256(Path(v).read_bytes()).hexdigest()
    assert sha('submission_13.csv')==BASE and sha('autoresearch/common/official_v20.ipynb')==V20
    Q,i,G,col,cl=band()
    print('column connectivity',[(c['bin'],c['contact_connected']) for c in cl],flush=True)
    T=verts(G).reshape(-1,2);lo=(-T.min(axis=0)-2.e-6).tolist();hi=(L-T.max(axis=0)+2.e-6).tolist()
    P=Q.copy();P[:,:2]-=P[:,:2].mean(axis=0);P[:,:2]*=1+2.5e-7
    V=verts(P).reshape(-1,2);P[:,:2]+=5.e-6-V.min(axis=0);L0=np.max(np.ptp(V,axis=0))+1.e-5
    dd=d/'control';dd.mkdir(exist_ok=True,parents=True)
    x=validate(dd,P,84,L0);positive=dict(file=x['file'],bound=float(L0),**v20_audit(dd/x['file'],L0))
    out=dict(L=L,baseline=BASE,notebook=V20,tilted=37,upright=47,columns=cl,
             certified_control=positive,rigid_physical_translation_bounds=[lo,hi],families=[])
    def save(): (d/'report.json').write_text(json.dumps(out,separators=(',',':'))+'\n')
    def run(name,k,motion,jitter,l,h,budget,stop):
        R=inner(G,col,k,motion,jitter);f=tree(R,l,h,budget,stop)
        U=dict(name=name,column=k,motion=motion,jitter=jitter,domain=[l,h],inner=R.tolist(),**f)
        out['families'].append(U);save()
        print(name,k,motion,f['nodes'],len(f['closed']),len(f['unresolved']),
              'blocked',round(f['closed_area']/np.prod(np.subtract(h,l)),6),
              'upper',max(x['cap'] for a in ('closed','unresolved') for x in f[a]),flush=True)
    run('rigid_full',None,(0.,0.),False,lo,hi,1300,.003)
    run('near_global_with_jitter',None,(0.,0.),True,[-.012]*2,[.045]*2,260,.002)
    for k in (1,6,10):
        assert any(z["bin"]==k and z["contact_connected"] for z in cl)
        for a,b in ((-.045,-.015),(-.015,.015),(.015,.045)):
            run('near_independent_one_column',k,(a,b),True,[-.012]*2,[.045]*2,185,.002)
    run('near_independent_three_columns',[1,6,10],(-.045,.045),True,[-.012]*2,[.045]*2,230,.002)
    save()
if __name__=='__main__':main()

