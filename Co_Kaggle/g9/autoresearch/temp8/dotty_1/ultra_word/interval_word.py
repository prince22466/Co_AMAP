"""Exact longitudinal interval scheduling for variable-width rational contact strands."""
import argparse, itertools,json,math
from pathlib import Path
from fractions import Fraction
import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import maximum_bipartite_matching
from scipy.spatial import cKDTree
from .word import axisbanks,rot_rational,combine,control
from ..ultra_slip.islands import safety
from autoresearch.common.geometry import bounds,side,groups,grid_side
S=Path(__file__).parent
P=4e-8
def exact_strand(L,pq,word,foot,trans,delta):
    c,s=rot_rational(*pq)
    M=np.array([[float(c),-float(s)],[float(s),float(c)]])
    rho=(c-s)/(c+s);drift=c-s
    phase,rat,jump,joint=word
    j=np.arange(-3,int(L*1.65)+4)
    V=[Fraction(int(x))+Fraction(jump,100)*(x>=joint) for x in j]
    omega=rho/drift if rat==0 else Fraction(rat,100)
    U=[drift*math.floor(omega*y+Fraction(phase,8)) for y in V]
    width=3
    keys=np.array([(int(i),k) for i in j for k in range(-width,width+1)],dtype=int)
    q=np.array([(float(x)+k,float(y)) for x,y in zip(U,V) for k in range(-width,width+1)])@M
    a=math.atan2(-float(s),float(c));d=M[1].copy()
    if foot==1:q=L-q;d=-d
    if foot==2:q=L-q[:,::-1];d=-d[::-1];a=-a
    q+=np.array([delta+trans,delta-trans])
    return np.c_[q,np.full(len(q),a)],keys,d

def intervals(T,Z,d,L,foot,collar,rho=.33):
    a=float(T[0,2]);c,s=math.cos(a),math.sin(a);h=.5*(abs(c)+abs(s))
    A=np.array([[1.,0.],[-1.,0.],[0.,1.],[0.,-1.]])
    wall=[L-h-P,-h-P,L-h-P,-h-P]
    if foot==0:A=np.r_[A,[[1.,1.]]];wall.append(L+collar)
    else:A=np.r_[A,[[-1.,-1.]]];wall.append(-L+collar)
    C=A@d;Q=np.array(wall)-T[:,:2]@A.T
    i0=np.where(C>1e-12,C,1.);j0=np.where(C<-1e-12,C,-1.)
    limit0=np.maximum(-rho,np.max(np.where(C<-1e-12,Q/j0,-np.inf),axis=1))
    limit1=np.minimum(rho,np.min(np.where(C>1e-12,Q/i0,np.inf),axis=1))
    inside=(limit0<=limit1+1e-10)&np.all((abs(C)>1e-12)|(Q>-1e-10),axis=1)
    E=cKDTree(T[:,:2]).sparse_distance_matrix(cKDTree(Z[:,:2]),math.sqrt(2)+rho+1e-6,output_type='coo_matrix')
    i,j=E.row,E.col
    dy=T[i,:2]-Z[j,:2]
    A=np.array([[1.,0.],[0.,1.],[c,s],[-s,c]])
    v=A@d;z=.5+h+P
    dd=dy@A.T;m=abs(v)>1e-11;vv=np.where(m,v,1.)
    X=(-z-dd)/vv;Y=(z-dd)/vv
    l=np.max(np.where(m,np.minimum(X,Y),-np.inf),axis=1)
    u=np.min(np.where(m,np.maximum(X,Y),np.inf),axis=1)
    ok=np.all(m|(abs(dd)<z),axis=1)&(l<u)
    blockers={}
    for i0,a,b in zip(i[ok],l[ok],u[ok]):blockers.setdefault(int(i0),[]).append((float(a),float(b)))
    pool=[]
    for i0 in np.flatnonzero(inside):
        lo,hi=limit0[i0],limit1[i0]
        for x,y in sorted(blockers.get(int(i0),[])):
            if y<lo:continue
            if x>hi:break
            if x>lo+1e-11:pool.append((int(i0),float(lo),float(x)))
            lo=max(lo,y)
            if lo>hi:break
        if lo<=hi:pool.append((int(i0),float(lo),float(hi)))
    return pool

def antichain(keys,pool,witness=True):
    ids=np.array([i for i,_,_ in pool],dtype=int)
    if not len(ids):return 0,None,None
    key=keys[ids];a=np.array([l for _,l,u in pool]);b=np.array([u for _,l,u in pool])
    dag=(key[:,None,0]<=key[None,:,0])&(key[:,None,1]>=key[None,:,1])
    i,j=np.where(dag&(a[:,None]>b[None,:]+2e-10))
    n=len(ids)
    H=csr_matrix((np.ones(len(i),dtype=np.int8),(i,j)),shape=(n,n))
    m=maximum_bipartite_matching(H,perm_type='column')
    c=int(n-sum(m>=0))
    if not witness:return c,None,None
    r=np.full(n,-1,dtype=int)
    for i,j in enumerate(m):
        if j>=0:r[j]=i
    U=m<0;V=np.zeros(n,dtype=bool);Q=list(np.flatnonzero(U))
    while Q:
        i=Q.pop()
        for j in H.indices[H.indptr[i]:H.indptr[i+1]]:
            if j==m[i] or V[j]:continue
            V[j]=True
            if r[j]>=0 and not U[r[j]]:U[r[j]]=True;Q.append(r[j])
    p=np.flatnonzero(U&~V)
    assert len(p)==c,(len(p),c)
    d=dag[p[:,None],p[None,:]]
    W0=np.max(np.where(d,a[p,None],-np.inf),axis=0)
    W1=np.min(np.where(d,b[p][None,:],np.inf),axis=1)
    assert np.all(W0<=W1+3e-10)
    assert len(set(ids[p]))==c
    return c,ids[p],np.c_[W0,W1]
def checker():
    rng=np.random.default_rng(411117)
    for trial in range(90):
        ij=np.array(list(itertools.product(range(3),range(2))))
        lo=rng.uniform(-.6,.6,6);hi=lo+rng.uniform(.03,.31,6)
        P=[(i,x,y) for i,(x,y) in enumerate(zip(lo,hi))]
        found,ids,w=antichain(ij,P,True)
        d=(ij[:,None,0]<=ij[None,:,0])&(ij[:,None,1]>=ij[None,:,1])
        fail=d&(lo[:,None]>hi[None,:])
        u=max(len(a) for a in itertools.chain.from_iterable(itertools.combinations(range(6),t) for t in range(7)) if not np.any(fail[list(a)][:,list(a)]))
        assert u==found,(found,u)
    return 90
def pool_side(L,outer,foot,collar):
    pre=[];ops=0;slots=0;max0=0
    words=[(0,0,0,4),(3,67,0,3),(6,0,14,4),(0,75,0,4)]
    for angle,word,trans,delta in itertools.product(((5,16),(76,243),(2,7)),words,(-.72,-.34,0.,.34,.72),(.0,.45,.95,1.40,1.85) if foot==0 else (-1.85,-1.40,-.95,-.45,0.)):
        T,K,d=exact_strand(L,angle,word,foot,trans,delta)
        J=intervals(T,outer,d,L,foot,collar)
        c,ids,W=antichain(K,J,True)
        ops+=1;slots+=len(J);max0=max(max0,c)
        if c<max0-2 or not c:continue
        for frac in (0.,.5,1.):
            p=T[ids].copy()
            p[:,:2]+=((1-frac)*W[:,0]+frac*W[:,1])[:,None]*d
            pre.append((p,(angle,word,trans,delta,frac,foot)))
    seen=set();R=[]
    for p,r in sorted(pre,key=lambda z:-len(z[0])):
        key=tuple(np.round(p.ravel(),6))
        if key not in seen:
            seen.add(key);R.append((p,r))
        if len(R)>=85:break
    return R,dict(single_upper=max0,slots=slots,exact_antichains=ops)
def trial(n,L,m,collar):
    outer=axisbanks(L,*m,True)
    p,A=pool_side(L,outer,0,collar)
    q,B=pool_side(L,outer,1,collar)
    s,C=pool_side(L,outer,2,collar)
    other=sorted(q+s,key=lambda z:-len(z[0]))
    best=(0,None)
    ct=0
    for a,r in p:
        if len(a)+len(other[0][0])<best[0]:break
        for b,z in other:
            if len(a)+len(b)<best[0]:break
            c,U=combine(a,b,False);ct+=1
            if c>best[0]:best=(c,(a,b,r,z))
    a,b,r,z=best[1];t,p=combine(a,b,True)
    return dict(n=n,L=L,axis=m,axes=len(outer),constructed=len(outer)+t,single_caps=[A,B,C],
                full_independent_upper=len(outer)+A['single_upper']+max(B['single_upper'],C['single_upper']),checks=ct,winner=[r,z]),np.r_[outer,p]
def main():
    a=argparse.ArgumentParser()
    a.add_argument('--out',required=True)
    a.add_argument('--baseline',type=Path,default=Path('submissions/submission_13.csv'))
    arg=a.parse_args()
    o=Path(arg.out);o.mkdir(parents=True,exist_ok=True)
    D=dict(control=control(o),combinatorial_control=checker(),records=[],offers=[])
    base={n:grid_side(n) for n in range(1,1001)}
    for n,r in groups(arg.baseline):
        base[n]=min(base[n],side(bounds([tuple(map(float,x)) for x in r])))
    for n,L,m,piv in ((107,10.84671,(8,9),1.85),(108,10.9047,(8,9),1.85),
                      (111,10.9996,(8,9),1.85),(111,10.9996,(9,8),2.6)):
        rec,p=trial(n,L,m,piv)
        rec['verification']=safety(p,o/f"witness{n}_{len(D['records'])}.csv",L)
        if len(p)>=n:
            w=safety(p[:n],o/f'candidate{n}.csv',L)
            if w['side']<base[n]-1e-8:D['offers'].append(dict(n=n,verified=w,baseline=base[n]))
        D['records'].append(rec)
        print(n,L,rec['constructed'],rec['full_independent_upper'],[q['single_upper'] for q in rec['single_caps']],flush=True)
        (o/'receipt.json').write_text(json.dumps(D,indent=2))
if __name__=='__main__':main()
