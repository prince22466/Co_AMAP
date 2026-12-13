"""190: independent occupancy skeleton. Local hard counts only, no submission."""
import os
for name in ['OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS','OMP_NUM_THREADS']:os.environ[name]='1'
from time import process_time
tick=process_time()
import numpy as np,csv,json,hashlib
from pathlib import Path
from ..ultra_318.strike import verts,sat_pairs,V20
from ..ultra_58_phasehub.core import audit_control
from scipy.spatial import cKDTree
import math
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
pins={'autoresearch/common/official_v20.ipynb':V20}
assert all(sha(k)==v for k,v in pins.items())
import scipy.sparse as sp
from scipy.sparse.csgraph import maximum_bipartite_matching
def tiles(W):
    L=np.arange(-6,7)
    da=(W-13)/2
    poses=[];layers=[]
    for sgn in [-1,1]:
        for p in range(25):
            cells=[(i/5,j/5,sgn)for i in range(-31,32)for j in range(-31,32)if(4*i+3*sgn*j)%25==p]
            layers.append(np.arange(len(poses),len(poses)+len(cells)))
            poses.extend(cells)
    start=len(poses)
    D=[(i*np.sqrt(.5),j*np.sqrt(.5),2)for i in range(-8,9)for j in range(-8,9)if(i+j)%2==0]
    D_ids=np.arange(start,start+len(D))
    poses.extend(D)
    pos={}
    for s in (-1,0,1):
        for t in (-1,0,1):
            ids=[]
            for i in L:
                for j in L:
                    pos[i,j,s,t]=len(poses);ids.append(len(poses))
                    poses.append((i+s*da,j+t*da,0))
            layers.append(np.array(ids))
    Q=np.array(poses)
    types=Q[:,2].astype(int).copy()
    Q[:,2]=np.where(types==2,np.pi/4,types*np.arctan(.75))
    V=verts(Q)
    assert np.abs(V).max()<=W/2+1e-10
    N=len(Q)
    X,Y=cKDTree(Q[:,:2]).query_pairs(1.415,output_type='ndarray').T
    G=np.zeros((N,N),bool)
    for k in range(0,len(X),50000):
        a,b=X[k:k+50000],Y[k:k+50000]
        bad=sat_pairs(Q,Q,a,b)<-1e-9
        G[a[bad],b[bad]]=G[b[bad],a[bad]]=True
    assert all(not G[np.ix_(v,v)].any()for v in layers+[D_ids])
    return Q,types,layers,D_ids,pos,G
def wall(pos,x,y,b):
    # x,y orientation-preserving stagger of the row and column split points
    xx=lambda j: x+(j>=b)-(j<0)
    yy=lambda i: y-(i>=1)+(i<0)
    return np.array([pos[i,j,1 if i>=(xx(j)if b else x)else -1,1 if j>=(yy(i)if b else y)else -1]for i in range(-6,7)for j in range(-6,7)])
def swap(A,B,G,favor_new=True):
    if not favor_new:return swap(B,A,G,True)
    removed=np.isin(B,A);B=B[~removed]
    F=G[np.ix_(A,B)]
    m=maximum_bipartite_matching(sp.csr_matrix(F),perm_type='row')
    free=np.ones(len(A),bool)
    free[m[m>=0]]=False
    marked=np.zeros(len(B),bool)
    seen=np.zeros(len(A),bool)
    while np.any(free&~seen):
        z=free&~seen
        seen|=z
        neighbors=F[z].any(0)
        marked|=neighbors
        assert (m[neighbors]>=0).all()
        free[m[neighbors]]=True
    Z=np.r_[A[free],B[~marked]]
    assert len(Z)==len(A)+len(B)-np.count_nonzero(m>=0)
    assert not G[np.ix_(Z,Z)].any()
    return Z
def schedules():
    # contrasting 2-D pivot offsets and staircase registers, no pose inputs
    for (a,b) in [(-4,1),(-3,2),(-2,3),(-1,4),(1,3),(2,2),(3,1),(4,0)]:
        for sigma in (-1,1):
            yield a,b,sigma,(a+b)%2,(a-b+1)%2
def bench(Q,t,L,D,P,G):
    addresses={(int(round(5*x)),int(round(5*y)),h):k for k,((x,y,_),h)in enumerate(zip(Q,t))if abs(h)==1}
    full=[]
    for a,b,sgn,x,y in schedules():
        pin=np.array([addresses[5*a-2,5*b-2,sgn],addresses[5*a+2,5*b+2,-sgn]])
        assert abs(sat_pairs(Q,Q,pin[:1],pin[1:])[0])<1e-10
        forbid=G[pin].any(0);forbid[pin]=True
        seed=wall(P,x,y,1)
        assert not G[np.ix_(seed,seed)].any()
        base=seed[~forbid[seed]]
        rotor=sorted(L[:50],key=lambda B:(not np.isin(B,pin).any(),int(B[0])))
        order=[D]+rotor+L[50:]+[D]
        result=[]
        for decoy in (False,True):
            X=base
            tape=[]
            for j,B in enumerate(order):
                B=B[~forbid[B]]
                old=X
                if decoy:
                    Y=B[~np.isin(B,X)]
                    X=np.r_[X,Y[~G[np.ix_(X,Y)].any(0)]]
                else:
                    X=swap(X,B,G,favor_new=False)
                add=len(set(X)-set(old))
                tape.append([len(X)+len(pin),add,len(old)+add-len(X)])
            X=np.r_[pin,X]
            assert not G[np.ix_(X,X)].any()and len(X)==len(set(X))
            hist=[int((t[X]==i).sum())for i in [0,-1,1,2]]
            result.append(dict(n=len(X),classes=hist,ids=X.tolist(),tape=tape))
        full.append(dict(a=a,b=b,sign=sgn,seed=len(base)+len(pin),arms=result))
    return full
def audit(out,X,W,C):
    # Positive margins while preserving side-one squares.
    Z=np.c_[X[:,:2]*(1+2.e-7)+1.e-6,X[:,2]]
    i,j=np.triu_indices(len(Z),1)
    raw=sat_pairs(X,X,i,j)
    p=sat_pairs(Z,Z,i,j);V=verts(Z);wall=np.minimum(V,W-V).min()
    assert np.minimum(verts(X),C-verts(X)).min()>-1e-10 and raw.min()>-1e-10 and p.min()>1.9e-7 and wall>2.e-7
    rec=audit_control(out,Z,W)
    assert rec['n']==len(Z) and len(rec['routes'])==4 and rec['side']<W
    return dict(n=len(Z),upright=int((abs(Z[:,2])<1e-8).sum()),pairs=len(i),
        nominal_min=raw.min(),min_sat=p.min(),min_wall=wall,
        v20=rec,sha256=sha(out/rec['file']))


root=Path(__file__).parent
import tempfile,gzip
from . import cover,finite

def seams(Z):
    # Maximum signed through-gap between occupied projection intervals.
    V=verts(Z)
    result=[]
    for d in (0,1):
        a,b=V[:,:,d].min(1),V[:,:,d].max(1)
        ix=np.argsort(a)
        result.append(float(np.max(a[ix][1:]-np.maximum.accumulate(b[ix])[:-1])))
    return result

def unsliced(Y):
    # Recursively peel available through-cuts. Return actual largest
    # non-sliceable descendant under this deterministic cut order only.
    if len(Y)<2:return Y
    V=verts(Y)
    for d in (0,1):
        a,b=V[:,:,d].min(1),V[:,:,d].max(1)
        ix=np.argsort(a)
        holes=np.flatnonzero(a[ix][1:]-np.maximum.accumulate(b[ix])[:-1]>-1e-8)
        if len(holes):
            k=holes[0]+1
            return max((unsliced(Y[ix[:k]]),unsliced(Y[ix[k:]])),key=len)
    return Y
def verify_width(name,C,W):
    Q,t,L,D,P,G=tiles(C)
    assert len(Q)==9604
    wall0=wall(P,0,0,0)
    blind=swap(wall0,D,G,False)
    assert len(wall0)==169 and len(D)==145 and len(blind)==177
    assert (t[blind]==2).sum()==49
    report=dict(C=C,hard_gate=W,vertices=len(G),edges=int(G.sum()//2),
                 control=dict(removed=len(set(wall0)-set(blind)),added=len(set(blind)-set(wall0)),
                 audit=audit(root/name/'planted',Q[blind]+[C/2,C/2,0],W,C)))
    runs=bench(Q,t,L,D,P,G)
    med=[]
    for label,idx in [('exchange',0),('greedy',1)]:
        def key(j):
            z=runs[j]['arms'][idx]
            return z['n'],sum(z['classes'][1:3])
        best=max(range(len(runs)),key=key)
        with tempfile.TemporaryDirectory(dir=root)as tmp:
            for j,data in enumerate(runs):
                z=data['arms'][idx]
                folder=root/name/label if j==best else Path(tmp)/str(j)
                Z=Q[z['ids']]
                z['seams']=seams(Z)
                z['audit']=audit(folder,Z+[C/2,C/2,0],W,C)
                assert z['audit']['n']==z['n']
        top=runs[best]
        z=top['arms'][idx]
        counts=[int(d['arms'][idx]['n'])for d in runs]
        report[label]=dict(best_index=best,anchor=[top[k]for k in ('a','b','sign')],counts=counts,
                        median=float(np.median(counts)),best=z['n'],species=z['classes'],
                        seams=z['seams'],audit=z['audit'])
        med.append(counts)
    report['paired_wins']=int((np.array(med[0])>med[1]).sum())
    assert report['paired_wins']==16
    Y=Q[runs[report['exchange']['best_index']]['arms'][0]['ids']]
    core=unsliced(Y)
    assert len(core)==148 and max(seams(core))<-.10
    report['core']=dict(n=len(core),seams=seams(core),angles=np.unique(core[:,2],return_counts=True)[1].tolist())
    print(name,report['control']['audit']['n'],[(r,report[r]['best'],report[r]['species'],report[r]['seams'])for r in ('exchange','greedy')],flush=True)
    evidence=root/name/'all_endpoints.json.gz'
    with evidence.open('wb')as raw:
        with gzip.GzipFile(fileobj=raw,mode='wb',mtime=0,filename='')as f:
            f.write(json.dumps(runs,sort_keys=True,allow_nan=False,separators=(',',':')).encode())
    report['evidence_sha']=sha(evidence)
    return report
def run():
    report=dict(pins=pins)
    for name,C,W in [('strict',13.999994,13.9999999),('material',13.991994,13.992)]:
        report[name]=verify_width(name,C,W)
    report['discrete']=finite.check(json.loads((root/'finite_weights.json').read_text()))
    report['continuous']=cover.check(np.asarray(json.loads((root/'weights.json').read_text()),dtype=np.int64))
    f=root/'receipt.json'
    f.write_text(json.dumps(report,indent=2,sort_keys=True,allow_nan=False)+'\n')
    print(sha(f),'cpu',process_time()-tick)
if __name__=='__main__':run()

