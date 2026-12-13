import os
for name in ['OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS','OMP_NUM_THREADS']:os.environ[name]='1'
from time import process_time
tick=process_time()
import numpy as np,csv,json,sys,hashlib
from pathlib import Path
from ..ultra_318.strike import verts,sat_pairs,V20,hv
from ..ultra_58_phasehub.core import audit_control
from scipy.spatial import cKDTree
W=15.799554977481999
L=15.804554977481999
def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()
pins={'submission_13.csv':'ecadd035ce47f529b11fcf64a8e96d741617e8d397a5e2d62da9e6faf6680616',
      'autoresearch/common/official_v20.ipynb':V20}
source_csv=next(p for p in (Path("submission_13.csv"),Path("submissions/submission_13.csv")) if p.is_file())
assert all(sha(source_csv if k=="submission_13.csv" else k)==v for k,v in pins.items())
A=np.array([[float(r[k])for k in ('x','y','angle')] for r in csv.DictReader(open(source_csv)) if r['n']=='234'])

assert len(A)==234
A[:,:2]-=verts(A).min((0,1))
A[:,2]=(A[:,2]+np.pi/4)%(np.pi/2)-np.pi/4
N=len(A)
np.set_printoptions(precision=6,suppress=True,linewidth=150)
assert abs(verts(A).max()-L)<1e-10
def contacts(P=A,reach=1.415):
    pairs=cKDTree(P[:,:2]).query_pairs(reach,output_type='ndarray')
    i,j=pairs.T
    vec=P[j,:2]-P[i,:2]
    a=P[i,2];b=P[j,2]
    AN=np.stack([a,a+np.pi/2,b,b+np.pi/2],1);axes=np.stack([np.cos(AN),np.sin(AN)],2)
    pr=np.einsum('iab,ib->ia',axes,vec)
    axes*=np.sign(pr[:,:,None])
    pr=abs(pr)
    C=(np.abs(np.cos(a-b))+np.abs(np.sin(a-b)))
    H=.5*(1+C)
    M=np.argmax(pr,1)
    return i,j,axes,pr-H[:,None],M,np.rad2deg(abs((a-b+np.pi/4)%(np.pi/2)-np.pi/4))
from scipy.optimize import linprog
from scipy.sparse import coo_matrix
from scipy.sparse import hstack,vstack,eye,csr_matrix
from itertools import combinations

height=hv(A)
# Each inequality a @ x <= b is resistance along chosen inward direction.
def graph(P):
    p,q,ax,pr,m,dab=contacts(P,3.8)
    order=np.lexsort((q,p));p,q,ax,pr,m,dab=(v[order]for v in [p,q,ax,pr,m,dab])
    rows=np.arange(len(p)); sep=np.max(pr,1)
    nrm=ax[rows,m]
    z=np.abs(np.cos(P[p,2]-P[q,2]))+np.abs(np.sin(P[p,2]-P[q,2]))
    l=.5*(1+z)
    return p,q,ax,pr,m,dab,sep,nrm,l
p,q,ax,proj,owner,angle,dist,nrm,lens=graph(A)
edges=list(zip(p,q));K=len(p)
CLEAR=4.e-7
FLIP=.010
OPTS=dict(threads=1,primal_feasibility_tolerance=1e-9,dual_feasibility_tolerance=1e-9)
def mlp(moves=(),extra=0.,drift=.65,axis=2,boxlim=0.,close=None):
    # width=pinned side only in orthogonal cost
    H=nrm.copy()
    for k,j in moves:H[k]=ax[k,j]
    V=np.arange(2*N).reshape(N,2)
    R=np.arange(K)
    ws=np.arange(2*N)
    i=np.r_[np.repeat(R,4), K+ws,K+2*N+ws,K+2*N+ws,K+4*N+ws,K+6*N+ws]
    j=np.r_[np.c_[V[p],V[q]].flatten(), ws,ws,np.full(2*N,2*N),ws,ws]
    a=np.r_[np.c_[H,-H].flatten(),-np.ones(2*N),np.ones(2*N),-np.ones(2*N),np.ones(2*N),-np.ones(2*N)]
    b=np.r_[-lens-extra,-np.repeat(height+extra,2),-np.repeat(height+extra,2),A[:,:2].ravel()+drift,-A[:,:2].ravel()+drift]
    U=coo_matrix((a,(i,j)),shape=(len(b),2*N+1)).tocsr()
    if axis<2:
        ids=K+2*N+np.arange(N)*2+1-axis
        U[ids,2*N]=0
        b[ids]+=L+boxlim
    if moves:
        # Force the old separating direction to be LOST; this is a physical 
        # displacement constraint, not a renaming of a corner tie.
        m=np.array([k for k,j in moves])
        rc=np.repeat(np.arange(len(m)),4)
        cc=np.c_[V[p[m]],V[q[m]]].ravel()
        B=coo_matrix((np.c_[-nrm[m],nrm[m]].ravel(),(rc,cc)),shape=(len(m),U.shape[1]))
        U=vstack([U,B]).tocsr()
        b=np.r_[b,lens[m]-FLIP]
    z=linprog(np.r_[np.zeros(2*N),1.],A_ub=U,b_ub=b,bounds=(None,None),options=OPTS)
    if not z.success or close is None:return z
    # Freeze width, then suppress irrelevant drifting of inactive shelves.
    L1=eye(2*N); zero=csr_matrix((2*N,1))
    T=vstack([hstack([U,csr_matrix((len(b),2*N))]),hstack([L1,zero,-L1]),hstack([-L1,zero,-L1])])
    xy=close[:,:2].ravel()
    tiebreak=linprog(np.r_[np.zeros(2*N+1),np.ones(2*N)],A_ub=T,b_ub=np.r_[b,xy,-xy],
        bounds=[(None,None)]*(2*N)+[(None,z.fun+5e-8)]+[(0,None)]*(2*N),options=OPTS)
    assert tiebreak.success
    return z,np.c_[tiebreak.x[:2*N].reshape(N,2),A[:,2]]
def audit(path,p,w):
    i,j=np.triu_indices(len(p),1)
    gap=sat_pairs(p,p,i,j);v=verts(p)
    assert gap.min()>1.5e-7 and v.min()>1.5e-7 and v.max()<w-1.5e-7
    r=audit_control(path,p,w)
    assert r['n']==len(p)and r['side']<w and len(r['routes'])==4
    info=dict(poses_sha256=sha(path/r['file']),hard_units=len(p),hard_pairs=len(i),min_gap=gap.min(),verification=r)
    info["min_wall"]=min(v.min(),w-v.max())
    return info


def menu(P,force=None,cross=False):
    # Old signed support is fixed, even where an orthogonal tie also exists.
    d=P[q,:2]-P[p,:2]
    allgap=np.einsum("ijk,ik->ij",ax,d)-lens[:,None]
    contacts=(allgap[np.arange(K),owner]<CLEAR+4e-7)&(allgap.max(1)<CLEAR+4e-7)
    for k in np.flatnonzero(contacts):
        if force is not None and force[k]<1e-4:continue
        if cross and angle[k]<15:continue
        can=np.flatnonzero((ax[k]@nrm[k]<np.cos(np.deg2rad(10)))&(allgap[k]<-1e-6)&(allgap[k]>=-.25))
        if not len(can):continue
        j=can[allgap[k,can].argmax()]
        yield int(k),int(j),float(-allgap[k,j])
def first():
    dual=[mlp(axis=axis) for axis in (0,1)]
    assert all(z.success and abs(z.fun-L)<1e-9 for z in dual)
    m=np.array([-z.ineqlin.marginals[:K]for z in dual])
    load=m.sum(0)
    candidates=sorted(menu(A,load,True),key=lambda d:(-load[d[0]]/d[2],d))
    return candidates,m
def normed(k,j,X):
    v=X[q[k],:2]-X[p[k],:2]
    return ax[k]@v-lens[k]
def physical(X,z,moves,folder):
    for k,j in moves:
        gap=normed(k,j,X)
        assert gap[owner[k]]<-.0099999 and gap[j]>2e-7
    return audit(folder,X,z.fun+2e-7)

def named(k):return [int(p[k]),int(q[k])] if k<K else ['xy'[(k-K)%2]+('+'if k>=K+2*N else '-'),int(((k-K)%(2*N))//2)]
def dump(path,data):
    path.write_text(json.dumps(data,sort_keys=True,indent=2)+'\n')
    return sha(path)
def setup(out):
    out.mkdir(exist_ok=True,parents=True)
    candidates,m=first()
    k,j,cost=candidates[0];moves=[(k,j)]
    reg=dict(candidates=[dict(pair=named(a),axes=m[:,a].tolist(),cost=t,score=m[:,a].sum()/t,next_axis=b) for a,b,t in candidates],
             first=moves,inputs=pins,reference=L,material=W)
    assert named(k)==[35,148]  # .65 registered LP; .45 calibration had a different dual basis
    print('first registration',dump(out/'register.json',reg))
    solved=mlp(moves,CLEAR,close=A);assert isinstance(solved,tuple),'no first realization; stop'
    z,X=solved
    info=physical(X,z,moves,out/'first')
    print('verified',z.fun,info['verification']['side'],normed(k,j,X))
    assert normed(k,j,X)[j]<2e-6
    init=np.r_[dist,(A[:,:2]-height[:,None]).ravel(),(L-A[:,:2]-height[:,None]).ravel()]
    got=np.r_[sat_pairs(X,X,p,q),(X[:,:2]-height[:,None]).ravel(),(z.fun+5e-8-X[:,:2]-height[:,None]).ravel()]
    use=-z.ineqlin.marginals[:K+4*N]
    assert -z.ineqlin.marginals[K+4*N:K+8*N].sum()<1e-7
    from scipy.sparse.csgraph import shortest_path
    ii=np.flatnonzero(use[:K]>1e-6)
    G=coo_matrix((np.ones(len(ii)),(p[ii],q[ii])),shape=(N,N)).tocsr()
    r=shortest_path(G,indices=[p[k],q[k]],directed=False).min(0)
    hops=np.r_[np.minimum(r[p],r[q]),np.tile(np.repeat(r,2),2)]
    new=np.flatnonzero((init>1e-5)&(got<2e-6)&(use>1e-6)&np.isfinite(hops))
    locked=[dict(id=int(t),support=named(t),old=init[t],now=got[t],load=use[t],hops=int(hops[t]))for t in sorted(new,key=lambda t:(hops[t],-use[t],t))]
    info.update(new=locked,before=proj[k].tolist(),after=normed(k,j,X).tolist(),opt=z.fun,
                normal_before=nrm[k].tolist(),normal_after=ax[k,j].tolist(),
                artificial_load=-z.ineqlin.marginals[-1],seed_bytes=hashlib.sha256(X.tobytes()).hexdigest())
    print('freeze',dump(out/'first.json',info),locked)
    assert locked,'no newly loaded contact; stop'
    return moves,z,X,locked[0]['id'],info

