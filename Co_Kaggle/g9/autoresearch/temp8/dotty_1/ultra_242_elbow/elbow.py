"""Anisotropic wall-latched L-bands with a tile-level shared elbow."""
import argparse,collections,hashlib,itertools,json,math
from pathlib import Path
import numpy as np
from scipy.sparse import csr_matrix,csr_array
from scipy.sparse.csgraph import maximum_bipartite_matching,maximum_flow
from scipy.spatial import cKDTree
from ..ultra_318.strike import V20,verts,intra,sat_pairs,validate,fold
from ..ultra_58_crossweave.crossweave import slice_matrix
from autoresearch.common.geometry import groups

PAD=7e-7
E=2e-7
L=15.99995
BW=(3,4,5,6,7,8,9)
PHASE=(0.,.5,1.)

def hv(a):return .5*(abs(np.cos(a))+abs(np.sin(a)))

def axes(a):return np.array([[np.cos(a),np.sin(a)],[-np.sin(a),np.cos(a)]])

def core(L,bx,by):
    nx,ny=16-bx,16-by
    i=np.array(list(itertools.product(range(nx),range(ny))),float)
    F=np.c_[.5+PAD+i*(1+PAD),np.zeros(len(i))]
    return F,nx*(1+PAD)+2*PAD,ny*(1+PAD)+2*PAD

def leg(L,b,start,phase,flip,delta=0.):
    # Exact positive solution on the decreasing span branch:
    # (b + (b-1)ε) cos θ + sin θ = band width.
    w=L-start-4*PAD;t=b+(b-1)*PAD
    a=np.arctan2(1.,t)+np.arccos(w/np.hypot(t,1.))+delta
    s,c=np.sin(a),np.cos(a)
    span=t*c+s;rise=t*s+c
    step=(1.+PAD)/c
    R=int(np.floor((L-rise-2*PAD)/step))+1
    if R<1:return np.empty((0,3)),0.
    trailing=L-rise-2*PAD-(R-1)*step
    x=start+2*PAD+hv(a)+.5*(w-span)
    y=PAD+hv(a)+phase*trailing
    a=flip*a
    i=np.array(list(itertools.product(range(b),range(R))),float);k,j=i.T
    X=x+k*(1+PAD)*c
    Y=y+j*step+(k if flip>0 else (b-1-k))*(1+PAD)*s
    P=np.c_[X,Y,np.full(len(i),a)]
    V=verts(P)
    assert np.min(V[:,:,0])>=start and np.min(V)>=0 and np.max(V)<=L+E
    assert intra(P)>2e-8
    return P,float(np.rad2deg(a))

def transpose(P):
    Q=P.copy();Q[:,:2]=P[:,::-1][:,1:]
    Q[:,2]=np.pi/2-P[:,2]
    assert np.max(abs(Q[:,0]-P[:,1]))<1e-12
    return Q

def cross_edges(A,B,threshold=E):
    X=cKDTree(A[:,:2]).query_ball_tree(cKDTree(B[:,:2]),1.415)
    i=np.repeat(np.arange(len(A)),list(map(len,X)))
    j=np.concatenate(X).astype(int)
    if not len(i):return i,j
    h=sat_pairs(A,B,i,j)<threshold
    return i[h],j[h]

def matching(A,B):
    i,j=cross_edges(A,B)
    if not len(i):return ((np.arange(len(A)),np.arange(len(B))),),0
    Ia=np.unique(i);Ib=np.unique(j)
    lookup_a={int(x):k for k,x in enumerate(Ia)}
    lookup_b={int(x):k for k,x in enumerate(Ib)}
    X=np.array([lookup_a[int(x)] for x in i],int);Y=np.array([lookup_b[int(x)] for x in j],int)
    M=csr_matrix((np.ones(len(i)),(X,Y)),shape=(len(Ia),len(Ib)))
    def cut(M):
        A=maximum_bipartite_matching(M,perm_type='column')
        U=np.flatnonzero(A<0).tolist();V=set()
        reverse={int(k):int(i) for i,k in enumerate(A) if k>=0}
        for x in U:
            for y in M.indices[M.indptr[x]:M.indptr[x+1]]:
                if y==A[x] or y in V:continue
                V.add(y)
                if y in reverse and reverse[y] not in U:U.append(reverse[y])
        return U,V,int(np.sum(A>=0))
    U,V,k=cut(M)
    X1=set(Ia)-set(Ia[U]);Y1=set(Ib[list(V)])
    U,V,q=cut(M.T.tocsr())
    assert k==q
    X2=set(Ia[list(V)]);Y2=set(Ib)-set(Ib[U])
    choices=[]
    for X,Y in ((X1,Y1),(X2,Y2)):
        a0=np.array(sorted(set(range(len(A)))-X));b0=np.array(sorted(set(range(len(B)))-Y))
        assert len(a0)+len(b0)==len(A)+len(B)-k
        choices.append((a0,b0))
    return choices,k

def strikes(L):
    s=.5*(1+L/16);return .5*(L-14*s)+s*np.arange(15)

def marker_shape(P,L):
    X=strikes(L)
    Q=np.array(list(itertools.product(X,X)),float)
    d=Q[:,None,:]-P[None,:,:2]
    c=np.cos(P[:,2]);s=np.sin(P[:,2])
    a=d[:,:,0]*c+d[:,:,1]*s
    b=-d[:,:,0]*s+d[:,:,1]*c
    return np.maximum(abs(a),abs(b)).T<.5-4*E

def cap(F,L):
    X=strikes(L)
    M=~np.any(marker_shape(F,L),axis=0).reshape(15,15)
    H=np.floor(L-slice_matrix(F,X,0).sum(axis=1)+5*E).astype(int)
    V=np.floor(L-slice_matrix(F,X,1).sum(axis=1)+5*E).astype(int)
    assert min(H)>=0 and min(V)>=0
    A=np.zeros((32,32),dtype=np.int32)
    A[0,1:16]=H;A[1:16,16:31]=M.astype(np.int32);A[16:31,-1]=V
    flow=int(maximum_flow(csr_array(A),0,31).flow_value)
    return len(F)+flow

def bank(F,L,cx,cy,tag,tries=100):
    # Complete only where a full upright can physically coexist. The
    # phase bank never enters the conservative continuous cap.
    g=.5+PAD+np.arange(15)*(1+PAD);s=L-15-16*PAD
    phase=np.unique(np.r_[np.linspace(0.,s,9),s])
    X=(g[:,None]+phase[None,:]).ravel()
    Z=np.array(list(itertools.product(X,X)))
    Z=Z[(Z[:,0]>cx+.5-2*E)|(Z[:,1]>cy+.5-2*E)]
    Q=np.c_[Z,np.zeros(len(Z))]
    i,j=cross_edges(F,Q)
    ok=np.ones(len(Q),dtype=bool);ok[j]=False;Q=Q[ok]
    if not len(Q):return F
    _,j=np.unique(Q.round(6),axis=0,return_index=True);Q=Q[np.sort(j)]
    n=len(Q);near=cKDTree(Q[:,:2]).query_pairs(1.415,output_type='ndarray')
    h=(np.abs(Q[near[:,0],:2]-Q[near[:,1],:2])<1+E).all(axis=1)
    near=near[h]
    G=np.eye(n,dtype=bool);G[near[:,0],near[:,1]]=True;G[near[:,1],near[:,0]]=True
    rng=np.random.default_rng(tag)
    deg=G.sum(axis=1);best=[]
    for i in range(tries):
        g0=deg+rng.normal(0,6.+(i%4)*5,n)
        live=np.ones(n,dtype=bool);S=[]
        for k in np.argsort(g0):
            if live[k]:S.append(int(k));live[G[k]]=False
        if len(S)>len(best):best=S
    for _ in range(12):
        A=G[:,best];x=A.sum(axis=1);extended=False
        for j,k in enumerate(best):
            U=np.flatnonzero((x==1)&A[:,j]&(np.arange(n)!=k))
            if len(U)<2:continue
            v=np.argwhere(np.triu(~G[np.ix_(U,U)],k=1))
            if len(v):
                a,b=v[0];best[j]=int(U[a]);best.append(int(U[b]));extended=True;break
        if not extended:break
    Q=np.r_[F,Q[best]]
    assert intra(Q)>2e-8
    return Q

def construct(L):
    out=[]
    for bx,by in itertools.product(BW,repeat=2):
        if bx<by:continue
        C,cx,cy=core(L,bx,by)
        a_axes=[(leg(L,bx,cx,i,j),i,j) for i,j in itertools.product(PHASE,(-1,1))]
        b_axes=[(leg(L,by,cy,i,j),i,j) for i,j in itertools.product(PHASE,(-1,1))]
        for ((A,aa),u,v),((Z,bb),x,y) in itertools.product(a_axes,b_axes):
            B=transpose(Z)
            S,k=matching(A,B)
            a0=A[np.max(verts(A)[:,:,1],axis=1)<cy-E]
            b0=B[np.max(verts(B)[:,:,0],axis=1)<cx-E]
            direct=[np.r_[C,A,b0],np.r_[C,a0,B]]
            record=dict(bands=[bx,by],degree=[aa,bb],phase=[u,x],hand=[v,y],
                        core=len(C),legs=[len(A),len(B)],corner_deletions=k,
                        baseline=[len(q) for q in direct],anchor=[cx,cy])
            clips=[]
            for i,j in S:
                F=np.r_[C,A[i],B[j]]
                if not clips or not np.array_equal(F,clips[0]):clips.append(F)
            out.append((record,A,B,C,direct,clips))
    return out

def main():
    a=argparse.ArgumentParser(description=__doc__);a.add_argument('out',type=Path);a.add_argument('--limit',type=int,default=65)
    args=a.parse_args();out=args.out;out.mkdir(exist_ok=True,parents=True)
    assert hashlib.sha256(Path('autoresearch/common/official_v20.ipynb').read_bytes()).hexdigest()==V20
    data=construct(L)
    U=[]
    for i,(r,A,B,C,direct,clips) in enumerate(data):
        r['clips']=[[len(F),cap(F,L)] for F in clips]
        r['controls_upper']=[cap(F,L) for F in direct]
        U.append((r,A,B,C,direct,clips))
        if (i+1)%160==0:print('capacity',i+1,max(max(t[1] for t in e[0]['clips']) for e in U),flush=True)
    U.sort(key=lambda t:(-max(c[1] for c in t[0]['clips']),-max(c[0] for c in t[0]['clips'])))
    answer=dict(width=L,official=V20,tags=len(U),prototype_count=sum(len(q[-1]) for q in U),
                all=[r for r,*z in U],matches=[],bests={})
    (out/'report.json').write_text(json.dumps(answer,separators=(',',':'))+'\n')
    chosen=[];freq=collections.Counter()
    for z in U:
        tag=tuple(z[0]['bands'])
        if freq[tag]>=12:continue
        freq[tag]+=1;chosen.append(z)
        if len(chosen)>=args.limit:break
    for e,(r,A,B,C,direct,clips) in enumerate(chosen):
        width=r['bands']
        row=dict(bands=width,phase=r['phase'],hand=r['hand'],degree=r['degree'],
                 upper=r['clips'],controls_upper=r['controls_upper'],actual={})
        for arm,F in (('matched_split',direct),('shared_elbow',clips)):
            X=[]
            for y,Q in enumerate(F):
                p=bank(Q,L,*r['anchor'],9961242+9*e+y,tries=40)
                x=float(np.ptp(verts(p).reshape(-1,2),axis=0).max())
                X.append((len(p),-x,p))
            n,_,Q=max(X,key=lambda t:t[:2])
            row['actual'][arm]=n
            if arm not in answer['bests'] or n>answer['bests'][arm]['n']:
                w=out/arm;w.mkdir(exist_ok=True)
                z=validate(w,Q,len(Q),L);z['path']=f'{arm}/{z["file"]}'
                z['case']=e;answer['bests'][arm]=z
        answer['matches'].append(row)
        print(e,width,row['actual'],row['upper'],flush=True)
        (out/'report.json').write_text(json.dumps(answer,separators=(',',':'))+'\n')
        if row['actual']['shared_elbow']>=242:break

if __name__=='__main__':main()
