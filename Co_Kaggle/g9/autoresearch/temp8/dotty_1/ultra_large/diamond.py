"""Analytic displaced rectangular diamond and four independent exact corner stair quotas."""
import argparse, itertools, math,json,hashlib,time
from pathlib import Path
import numpy as np
from scipy.spatial import cKDTree
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import maximum_bipartite_matching
from autoresearch.common.geometry import bounds,side,groups,grid_side
from ..vacancy_relax import check,repair_uniform
from ..ultra_exchange.multi_exchange import gate
from ..frontier_budget import lift
S=Path(__file__).parent
PAD=2e-8
sq2=math.sqrt(2.)
def corners(L):
    P=[]
    for sx,sy in ((1,1),(-1,1),(-1,-1),(1,-1)):
        c=np.array([(i,j) for i in range(math.floor(L)) for j in range(math.floor(L))])
        xy=(L/2-.5-c)*[sx,sy]
        P.append((xy,c.sum(axis=1)))
    return P
def simpleopts(A,R,L):
    # Enumerate one-dimensional contact events; extremal shifts closest to zero
    # suffice for their corner count. Opposite endpoints evaluated conservatively.
    E=[-R,0.,R]
    kmax=math.floor(L)
    for k in range(1,kmax+1):
        v=A-k
        if -R<=v<=R:E.extend([v,-v])
    W={}
    for s in E:
        if abs(s)>R+2e-10:continue
        p=max(0,min(kmax,math.floor(A-s+2e-11)))
        q=max(0,min(kmax,math.floor(A+s+2e-11)))
        if (p,q) not in W or abs(s)<abs(W[p,q]):W[p,q]=s
    return [(p,q,s) for (p,q),s in W.items()]
def select(L,P,quota,pose=False):
    NE,NW,SW,SE=[a[c<q] for (a,c),q in zip(P,quota)]
    A=np.r_[NE,SW];B=np.r_[NW,SE]
    # The diagonally-opposed groups are separated by an entire core width.
    # This can also be checked directly for degenerate quotas.
    if len(NE) and len(SW):
        ep=cKDTree(NE).sparse_distance_matrix(cKDTree(SW),1.415,output_type='coo_matrix')
        if np.any(np.max(abs(NE[ep.row]-SW[ep.col]),axis=1)<1-2e-11):raise ValueError(('A',quota))
    if len(NW) and len(SE):
        ep=cKDTree(NW).sparse_distance_matrix(cKDTree(SE),1.415,output_type='coo_matrix')
        if np.any(np.max(abs(NW[ep.row]-SE[ep.col]),axis=1)<1-2e-11):raise ValueError(('B',quota))
    if not len(A) or not len(B):return len(A)+len(B),np.r_[A,B]
    e=cKDTree(A).sparse_distance_matrix(cKDTree(B),1.415,output_type='coo_matrix')
    i,j=e.row,e.col
    hit=np.max(abs(A[i]-B[j]),axis=1)<1-2e-11
    i,j=i[hit],j[hit]
    graph=csr_matrix((np.ones(len(i),dtype=np.int8),(i,j)),shape=(len(A),len(B)))
    m=maximum_bipartite_matching(graph,perm_type='column')
    c=int(len(A)+len(B)-sum(m>=0))
    if not pose:return c,None
    inv=np.full(len(B),-1)
    for i,j in enumerate(m):
        if j>=0:inv[j]=i
    reachA=m<0;reachB=np.zeros(len(B),bool)
    q=list(np.flatnonzero(reachA))
    while q:
        i=q.pop()
        for j in graph.indices[graph.indptr[i]:graph.indptr[i+1]]:
            if j==m[i] or reachB[j]:continue
            reachB[j]=True
            if inv[j]>=0 and not reachA[inv[j]]:reachA[inv[j]]=True;q.append(inv[j])
    p=np.r_[A[reachA],B[~reachB]]
    assert len(p)==c
    return c,p
def potential(L):
    k=math.floor(L)
    tri=lambda x:x*(x+1)//2
    P=corners(L)
    states={}
    uncropped=0;slots=0
    for m in range(1,math.floor(L*sq2)):
        for n in range(1,m+1):
            R=L-(m+n)/sq2
            if R<0:continue
            a=L-1-m/sq2-PAD
            b=L-1-n/sq2-PAD
            for q1,q3,s in simpleopts(a,R,L):
                for q2,q4,t in simpleopts(b,R,L):
                    if abs(s)+abs(t)>R-2e-9:continue
                    quota=(q1,q2,q3,q4)
                    estimate=m*n+sum(map(tri,quota))
                    if estimate>uncropped:uncropped=estimate
                    if quota not in states or m*n>states[quota][0]:
                        states[quota]=(m*n,estimate,m,n,float(s),float(t))
                    slots+=1
    best=(0,None)
    ct=0
    for quota,(n,screen,a,b,s,t) in sorted(states.items(),key=lambda x:-x[1][1]):
        if screen<=best[0]:break
        cap,_=select(L,P,quota)
        if cap+n>best[0]:
            best=(cap+n,(quota,a,b,s,t,screen))
        ct+=1
    return best,dict(states=int(slots),distinct_quota=len(states),solved_matches=ct,naive_no_corner_overlap=uncropped)
def build(L,recipe):
    quota,m,n,s,t,k=recipe
    cap,ar=select(L,corners(L),quota,True)
    R=np.array([[1.,1.],[-1.,1.]])/sq2
    cor=(np.array([(i,j) for i in range(m) for j in range(n)])-(np.array([m,n])-1)/2)@R
    cor+=np.array([(s-t)/2,(s+t)/2])
    return np.r_[np.c_[cor,np.full(len(cor),np.pi/4)],np.c_[ar,np.zeros(len(ar))]]
def prove(p,path):
    r,w=check(repair_uniform(p)[0])
    assert r,(len(p),w)
    return dict(count=len(p),side=w,route=gate(path,len(p),r))
def main():
    a=argparse.ArgumentParser()
    a.add_argument('--out',required=True);a.add_argument('--baseline',type=Path,default=Path('submissions/submission_13.csv'))
    a.add_argument('--phase',default='scan',choices=['scan','quick'])
    args=a.parse_args()
    o=Path(args.out);o.mkdir(parents=True,exist_ok=True)
    L=2+1/sq2+2e-6
    (c,fit),stats=potential(L);assert c>=5,(c,fit,stats)
    data=dict(control=prove(build(L,fit),o/'control.csv'),records=[],offers=[])
    base={n:grid_side(n) for n in range(1,1001)}
    for n,r in groups(args.baseline):
        base[n]=min(base[n],side(bounds([tuple(map(float,x)) for x in r])))
    sizes=[(344,18.99),(345,18.988),(357,18.988),(318,17.988),(282,16.988),(250,15.988),(384,19.988),(395,19.988),(480,21.988),(529,22.988)]
    if args.phase=='scan':
        wanted=[]
        for n in range(250,1001):
            if n>610 and n%2==0:continue
            if n in range(300,360) or n in range(375,405) or (n%5==1 and n<650):
                # Exact final decimals decide, screen only with a deliberate strict target guard.
                wanted.append((n,float(base[n])-1e-6))
        sizes=sizes+wanted
    cache={}
    for n,L in sizes:
        if L not in cache:cache[L]=potential(L)
        (k,fit),stats=cache[L]
        R=dict(target=n,L=L,count=k,fit=fit,**stats)
        print(n,L,k,fit,flush=True)
        if k>=n or n in (250,282,318,344,345,357,384,395,480,529):
            proof=prove(build(L,fit),o/f'witness_{n}_{len(data["records"])}.csv')
            R['verified']=proof
            if k>=n:
                r,w=check(repair_uniform(build(L,fit)[:n])[0])
                if r is not None and w+1e-8<base[n]:
                    offer=dict(target=n,side=w,delta=float((base[n]-w)/math.sqrt(n)),gate=gate(o/f'offer_{n}.csv',n,r),projected_gain=sum(lift(base,n,w).values()),baseline=base[n])
                    data['offers'].append(offer);print('OFFER',offer,flush=True)
        data['records'].append(R)
        (o/'receipt.json').write_text(json.dumps(data,indent=2))
if __name__=='__main__':main()
