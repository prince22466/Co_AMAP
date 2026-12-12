"""Rational-slope corner caps: exact finite event count, wall assembly, then bipartite pruning."""
import argparse, itertools, json, math
from pathlib import Path
import numpy as np
from scipy.spatial import cKDTree
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import maximum_bipartite_matching
from autoresearch.common.geometry import bounds,side,groups,grid_side
from ..vacancy_relax import check, repair_uniform
from ..ultra_exchange.multi_exchange import gate
from ..frontier_budget import lift
S=Path(__file__).parent
PAD=2e-8
FAMILIES=((1,8),(1,5),(1,4),(1,3),(2,5),(1,2),(3,5),(2,3),(3,4),(4,5),(5,6),(7,8),(9,10),(1,1))
def dataset(L,u,v):
    c=np.array([(i,j) for i in range(math.floor(L)) for j in range(math.floor(L))],dtype=float)
    grid=L/2-.5-c
    kinds=[]
    for a,d in ((u,v),(v,u)):
        cost=c@np.array([a,d])
        ix=np.argsort(cost,kind='stable')
        kinds.append((cost[ix],grid[ix]))
    return kinds
def opposite(A,R,cost):
    events=(A-cost[(abs(A-cost)<=R+1e-10)])
    E=np.unique(np.r_[0.,-R,R,events,-events])
    E=E[(abs(E)<=R+1e-9)]
    plus=np.searchsorted(cost,A+E+2e-11,side='right')
    minus=np.searchsorted(cost,A-E+2e-11,side='right')
    result=[]
    for m,n in set(zip(minus.tolist(),plus.tolist())):
        lo=max(-R,cost[n-1]-A-1e-10) if n else -R
        hi=min(R,A-cost[m-1]+1e-10) if m else R
        if lo<=hi:result.append((int(m),int(n),float(lo),float(hi)))
    return sorted(result,key=lambda r:-sum(r[:2]))
def setup(u,v):
    axes=np.array([[1.,0.],[-1.,0.],[0.,1.],[0.,-1.],[u,-v],[-u,v],[v,u],[-v,-u]])
    i,j=np.triu_indices(8,1)
    M=np.stack((axes[i],axes[j]),axis=1)
    good=abs(np.linalg.det(M))>1e-10
    return axes,np.linalg.inv(M[good]),i[good],j[good]
def meeting(geom,a,b,Sx,Sy):
    U,V,i,j=geom;l0,r0=a;l1,r1=b
    w=np.array([r0,-l0,r1,-l1,Sx,Sx,Sy,Sy])
    p=np.einsum('ijk,ik->ij',V,np.c_[w[i],w[j]])
    keep=np.max(p@U.T-w,axis=1)<=2e-10
    if not np.any(keep):return None
    return p[keep].mean(axis=0)
def cap_points(Data,tot):
    _,U=Data[0];_,V=Data[1]
    return U[:tot[0]],V[:tot[1]]*[-1,1],-U[:tot[2]],V[:tot[3]]*[1,-1]
def select(Data,tot,pose=False):
    NE,NW,SW,SE=cap_points(Data,tot)
    A=np.r_[NE,SW];B=np.r_[NW,SE]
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
def search(n,L,keep_floor):
    from .marker import minmarkers
    rec=dict(target=n,L=L,full_models=0,marker_pruned=0,unpadded_opposite_bound=0,wall_feasible_quota_models=0,match_models=0,records=[])
    best_count=0;best=None
    for p,q in FAMILIES:
        den=math.hypot(p,q);u=q/den;v=p/den
        dat=dataset(L,u,v);geom=setup(u,v);counts={}
        shapes=[]
        for m in range(1,math.floor(L/u)+1):
            for k in range(1,m+1):
                X=(L-u*m-v*k)/2-PAD;Y=(L-v*m-u*k)/2-PAD
                if X<0 or Y<0:continue
                rec['full_models']+=1
                if math.floor(L)**2+m*k-minmarkers(m,k,p,q)<max(keep_floor,best_count+1):
                    rec['marker_pruned']+=1;continue
                Au=(u+v)*(L/2-1)-m/2-PAD
                Av=(u+v)*(L/2-1)-k/2-PAD
                P=opposite(Au,u*X+v*Y,dat[0][0])
                Q=opposite(Av,v*X+u*Y,dat[1][0])
                if not P or not Q:continue
                upper=m*k+sum(P[0][:2])+sum(Q[0][:2])
                rec['unpadded_opposite_bound']=max(rec['unpadded_opposite_bound'],upper)
                if upper>=max(keep_floor,best_count+1):shapes.append((upper,m,k,X,Y,P,Q))
        found=0
        for upper,m,k,X,Y,P,Q in sorted(shapes,key=lambda x:-x[0]):
            if upper<max(keep_floor,best_count+1):break
            for z1,z3,l,r in P:
                if m*k+z1+z3+sum(Q[0][:2])<max(keep_floor,best_count+1):break
                for z2,z4,L0,H0 in Q:
                    if m*k+z1+z3+z2+z4<max(keep_floor,best_count+1):break
                    g=meeting(geom,(l,r),(L0,H0),X,Y)
                    if g is None:continue
                    rec['wall_feasible_quota_models']+=1
                    Z=(z1,z2,z3,z4)
                    if Z in counts:cap=counts[Z]
                    else:
                        cap,_=select(dat,Z);counts[Z]=cap;rec['match_models']+=1
                    good=m*k+cap
                    found=max(found,good)
                    if good>=keep_floor and good>best_count:
                        best_count=good;best=dict(n=good,core=[m,k],angle=[p,q],shift=list(map(float,g)),quotas=list(Z),unmatched_optimistic=m*k+sum(Z));print('best',n,best,flush=True)
        rec['records'].append(dict(angle=[p,q],core_shapes=len(shapes),count_matches=len(counts),best_above_floor=found))
    rec['best']=best
    # If some model upper exceeds floor but found count never rises above it,
    # pruning implies no omitted recipe can reach the floor threshold.
    rec['global_upper']=max(keep_floor-1,best_count)
    return rec
def build(L,r):
    m,n=r['core'];p,q=r['angle'];s,t=r['shift']
    u=q/math.hypot(p,q);v=p/math.hypot(p,q)
    e=np.array([[u,v],[-v,u]])
    z=(np.array([(i,j) for i in range(m) for j in range(n)])-(np.array([m,n])-1)/2+np.array([s,t]))@e
    dat=dataset(L,u,v);c,a=select(dat,r['quotas'],True)
    p=np.r_[np.c_[z,np.full(len(z),math.atan2(v,u))],np.c_[a,np.zeros(len(a))]]
    assert len(p)==r['n']
    return p
def verify(P,fn):
    r,w=check(repair_uniform(P)[0]);assert r is not None
    return dict(count=len(P),side=w,route=gate(fn,len(P),r))
def main():
    a=argparse.ArgumentParser()
    a.add_argument('--out',required=True);a.add_argument('--baseline',type=Path,default=Path('submissions/submission_13.csv'))
    arg=a.parse_args()
    o=Path(arg.out);o.mkdir(parents=True,exist_ok=True)
    L=2+1/math.sqrt(2)+2e-6
    ctl=search(5,L,5);assert ctl['best']['n']>=5
    rpt=dict(control=verify(build(L,ctl['best']),o/'control.csv'),records=[],offers=[])
    base={n:grid_side(n) for n in range(1,1001)}
    for n,r in groups(arg.baseline):
        base[n]=min(base[n],side(bounds([tuple(map(float,x)) for x in r])))
    for n,L,floor in ((344,18.99072,334),(345,18.988,334),(357,18.988,334),(384,19.988,373),(345,18.9999,338),(250,15.988,233),(282,16.988,263),(318,17.988,299)):
        r=search(n,L,floor)
        if r['best']:
            P=build(L,r['best']);r['verified']=verify(P,o/f'witness_{n}_{len(rpt["records"])}.csv')
            if len(P)>=n:
                rows,w=check(repair_uniform(P[:n])[0])
                if rows is not None and w+1e-8<base[n]:
                    found=dict(n=n,side=w,baseline=base[n],gain=sum(lift(base,n,w).values()),gate=gate(o/f'offer_{n}.csv',n,rows));rpt['offers'].append(found);print('OFFER',found,flush=True)
        rpt['records'].append(r)
        print('target',n,L,'final',r['global_upper'],r['best'],flush=True)
        (o/'receipt.json').write_text(json.dumps(rpt,indent=2))
if __name__=='__main__':main()
