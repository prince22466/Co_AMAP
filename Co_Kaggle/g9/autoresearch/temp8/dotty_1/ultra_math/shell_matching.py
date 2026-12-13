"""Interlocking nested-shell packings. Uniform pitch per layer, independent sliding phase per shell arm. Exact bipartite maximum matching per sampled pair."""
import argparse, csv, hashlib, json, math
from pathlib import Path
import numpy as np
from scipy.spatial import cKDTree
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import maximum_bipartite_matching
from autoresearch.common.geometry import bounds,grid_side,groups,side
from autoresearch.common.score_official import verify
from ..vacancy_relax import repair_uniform

def layer(R,L,angle,xy,style,rng):
    # Four rectangles [0,R-1] x [0,1] and their quarter turns do not overlap.
    # An arm can slide all of its unit squares freely anywhere inside this strip.
    pts=[]
    while R>=2:
        m=math.floor(R-1)
        frac=R-1-m
        for arm in range(4):
            t=([0,1,.5][style] if style<3 else (arm%2 if style==3 else rng.integers(2) if style==4 else rng.random()))
            x=-R/2+.5+np.arange(m)+frac*t
            y=np.full(m,-R/2+.5)
            if arm==0: z=np.c_[x,y]
            elif arm==1: z=np.c_[-y,x]
            elif arm==2: z=np.c_[-x,-y]
            else: z=np.c_[y,-x]
            pts.extend(z)
        R-=2
    if R>=1: pts.append([0.,0.])
    if not pts:return np.empty((0,2))
    u,v=np.cos(angle),np.sin(angle)
    p=np.asarray(pts)@np.array([[u,v],[-v,u]])+xy
    margin=.5*(abs(u)+abs(v))
    return p[np.max(np.abs(p),axis=1)<=L/2-margin+1e-13]

def pair(A,B,angle,poses=False):
    if not len(A) or not len(B):
        if not poses: return len(A)+len(B)
        return np.r_[np.c_[A,np.zeros(len(A))],np.c_[B,np.full(len(B),angle)]]
    e=cKDTree(A).sparse_distance_matrix(cKDTree(B),1.415,output_type='coo_matrix')
    i,j=e.row,e.col
    c,s=np.cos(angle),np.sin(angle)
    d=A[i]-B[j]
    rot=d@np.array([[c,-s],[s,c]])
    threshold=.5*(1+abs(c)+abs(s))
    mask=np.maximum(np.max(abs(d),axis=1),np.max(abs(rot),axis=1))<threshold+1e-10
    i,j=i[mask],j[mask]
    adj=csr_matrix((np.ones(len(i),dtype=np.int8),(i,j)),shape=(len(A),len(B)))
    m=maximum_bipartite_matching(adj,perm_type='column')
    count=int(len(A)+len(B)-sum(m>=0))
    if not poses:return count
    inv=np.full(len(B),-1)
    for k,j in enumerate(m):
        if j>=0:inv[j]=k
    reachedA=m<0; reachedB=np.zeros(len(B),dtype=bool)
    frontier=list(np.flatnonzero(reachedA))
    while frontier:
        k=frontier.pop()
        for j in adj.indices[adj.indptr[k]:adj.indptr[k+1]]:
            if j==m[k] or reachedB[j]:continue
            reachedB[j]=True
            if inv[j]>=0 and not reachedA[inv[j]]:
                reachedA[inv[j]]=True
                frontier.append(inv[j])
    p=np.r_[np.c_[A[reachedA],np.zeros(sum(reachedA))],np.c_[B[~reachedB],np.full(sum(~reachedB),angle)]]
    assert len(p)==count
    return p

def proof(p):
    p,_=repair_uniform(p)
    rows=[[format(v,'.17g') for v in q] for q in p]
    r=verify((len(rows),rows))
    rr=verify((len(rows),[[str(float(v)) for v in q] for q in rows]))
    assert r[2] and rr[2],(r,rr)
    return dict(n=len(p),side=float(r[2]),roundtrip=float(rr[2]),rows=rows)

def probe(n,L,num):
    rng=np.random.default_rng(41173+n)
    best=(-1,None)
    for t in range(num):
        if t==0:
            a=np.pi/4; styA=styB=0; origin=np.zeros(2); R=2*math.ceil(L)+1
        else:
            styA=(t//2)%6; styB=(t//9)%6
            a=(np.pi/4 if t%11==0 else (rng.beta(.7,1.3)*np.pi/4))
            origin=rng.uniform(-.7,.7,2) if t%4==0 else np.zeros(2)
            R=(int(np.ceil(L*math.sqrt(2)))+rng.uniform(0,2))
            if t%3==0:R=2*math.ceil(L)+1+rng.uniform(0,.99)
        A=layer(L,L,0.,np.zeros(2),styA,rng)
        B=layer(R,L,a,origin,styB,rng)
        k=pair(A,B,a)
        if k>best[0]:
            best=(k,dict(trial=t,angle=float(a),layers=[len(A),len(B)],R=float(R),origin=list(origin),styles=[styA,styB],p=pair(A,B,a,True)))
    k,recipe=best;p=recipe.pop('p')
    out=proof(p)
    return dict(target=n,given_side=L,tries=num,best=k,gap=n-k,recipe=recipe,verified_side=out['side'],roundtrip=out['roundtrip']),out['rows']

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--trials',type=int,default=128)
    parser.add_argument('--baseline',default='submission_13.csv')
    parser.add_argument('--output',default=None)
    args=parser.parse_args()
    base={n:grid_side(n) for n in range(1,1001)}
    for n,r in groups(Path(args.baseline)):
        base[n]=min(base[n],side(bounds([tuple(map(float,x)) for x in r])))
    targets=[(5,2+1/math.sqrt(2)+1e-6),(28,5.8248429128),(75,8.9573),(115,10.992),(138,11.99),(190,13.99),(219,14.99),(283,16.99),(317,17.9844),(318,17.9844)]
    rs=[];offers=[]
    for n,L in targets:
        rec,rows=probe(n,L,args.trials)
        rs.append(rec);print(json.dumps(rec),flush=True)
        for t in range(1,len(rows)+1):
            if rec['verified_side']<base[t]-2e-7:
                result=verify((t,rows[:t]))
                if result[2] and float(result[2])<base[t]-2e-7:offers.append([t,float(result[2]),float(base[t])])
    print("offers",offers,flush=True)
    if args.output:
        Path(args.output).write_text(json.dumps(dict(baseline_sha256=hashlib.sha256(Path(args.baseline).read_bytes()).hexdigest(),records=rs,offers=offers),indent=2))
if __name__=='__main__':main()
