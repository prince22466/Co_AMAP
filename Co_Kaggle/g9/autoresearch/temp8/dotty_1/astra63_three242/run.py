"""242: linked complementary facets. Local hard counts only, no submission."""
import os
for name in ['OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS','OMP_NUM_THREADS']:os.environ[name]='1'
from time import process_time
tick=process_time()
import numpy as np,json,hashlib
from pathlib import Path
from ..ultra_318.strike import verts,sat_pairs,V20
from ..ultra_58_phasehub.core import audit_control
from scipy.spatial import cKDTree
W=15.995
C=15.994990
def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()

assert sha("autoresearch/common/official_v20.ipynb")==V20

from scipy.optimize import linprog
import warnings,resource
warnings.filterwarnings('ignore',message='Unrecognized options detected.*')
from scipy.sparse import csr_matrix
from scipy.spatial import cKDTree
def mesh(P):
    K=cKDTree(P[:,:2]).query_pairs(1.415,output_type='ndarray')
    i,j=K.T
    z=sat_pairs(P,P,i,j)<-1.e-10
    G=np.zeros((len(P),len(P)),bool)
    G[i[z],j[z]]=G[j[z],i[z]]=True
    return G


def cliques(G):
    # Bitset Bron-Kerbosch maximal cliques; order by degree.
    n=len(G)
    A=[int.from_bytes(x,'little')for x in np.packbits(G,axis=1,bitorder='little')]
    cols=[]
    def extend(s,p,x):
        if not (p or x):cols.append(s); return
        t=p|x
        pivot=(t&-t).bit_length()-1
        todo=p&~A[pivot]
        while todo:
          head=todo&-todo
          k=head.bit_length()-1
          extend(s+[k],p&A[k],x&A[k])
          p^=head
          x|=head
          todo^=head
    p=(1<<n)-1;x=0
    for i in np.argsort(G.sum(1),kind='stable'):
       i=int(i)
       u=1<<i
       extend([i],p&A[i],x&A[i])
       p^=u;x|=u
    rows,idx=zip(*((i,j)for i,u in enumerate(cols)for j in u))
    R=csr_matrix((np.ones(len(rows)),(rows,idx)),shape=(len(cols),n))
    return R
def hexhost(C=C):
 D=C-15
 i,j=np.indices((15,15)).reshape(2,-1)
 return np.vstack([np.c_[i+.5+u,j+.5+v,np.zeros(len(i))]for u in (0,D)for v in(0,D)])
def lpup(X):
    r=linprog(np.ones(X.shape[0]),-X.T,-np.ones(X.shape[1]),method='highs-ds',options={'threads':1})
    assert r.success
    return -r.ineqlin.marginals,r.x


def zipper(c,s,slip,C=C,hinge=0.):
 t=np.arctan2(s,c)
 h=(c+s)/2
 d=.5/c;sep=2*h-s/c*d
 kappa=c*c-s*s
 # shift of seam, free outer tips align to opposite axial shoulders
 z=np.arange(-21,22)
 j,k=np.meshgrid(z,z);j=j.ravel();k=k.ravel()
 A=[];L=[];V=[]
 for hand in (1,-1):
    phase=slip*kappa**(2*np.maximum(2-k,0))*(-kappa if hand==1 else 1)
    l=j+phase
    x=C/2-hand*(sep/2+l*c)
    y=C/2-hand*d/2+k/c-l*s+hinge
    P=np.c_[x,y,np.full(len(k),hand*t)]
    keep=np.minimum(P[:,:2],C-P[:,:2]).min(1)>=h-1.e-10
    A.append(P[keep]);L.append(np.c_[j[keep],k[keep]]); V.append(phase[keep])
 return A,L,V
def join(H,A,L,low=-1,high=1):
 P=np.vstack([H]+A)
 G=mesh(P)
 offsets=[len(H),len(H)+len(A[0])]
 seeds=np.concatenate([np.flatnonzero((z[:,0]==0)&(z[:,1]>=low)&(z[:,1]<=high))+o for o,z in zip(offsets,L)])
 assert not G[seeds][:,seeds].any()
 return P,G,seeds
def allowed(G,S):
 k=~G[S].any(0);k[S]=False;return k


def chart(c,s):
    κ=c*c-s*s
    r=(C/2-(c+s)+s/(4*c*c))/c
    τ=r-np.floor(r)
    phases=[-τ/κ,τ,0]
    H=hexhost()
    L=[];R=[];ids=[]
    for A in phases:
       G,J,_=zipper(c,s,A)
       L.append(G[0]);R.append(G[1])
       ids.append([np.flatnonzero((z[:,0]==0)&(abs(z[:,1])<=1))for z in J])
    P=np.vstack([H]+L+R)
    G=mesh(P)
    S=[]
    for i,tag in enumerate(ids):
      p=tag[0]+len(H)+sum(len(u)for u in L[:i])
      q=tag[1]+len(H)+sum(len(u)for u in L)+sum(len(u)for u in R[:i])
      S.append(np.r_[p,q])
    return P,G,S,phases


def primal(P,X,w):
 r=linprog(-w,A_ub=X,b_ub=np.ones(X.shape[0]),bounds=(0,1),method='highs-ds',options={'threads':1})
 assert r.success
 return r.x
def single(c,s,kind):
 r=(C/2-(c+s)+s/(4*c*c))/c
 τ=r-np.floor(r)
 slip=[-τ/(c*c-s*s),τ,0][kind]
 A,L,V=zipper(c,s,slip)
 return join(hexhost(),A,L)

def audit(out,X,W=W,C=C):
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


def close(G,X,forced=0):
    # Recheck the integer mass and pairwise clique membership, not solver status.
    _,y=lpup(X)
    z=np.ceil(np.maximum(y,0)*1000000).astype(np.int64)
    assert min(X.astype('int64').T@z)>=1000000
    for t in np.flatnonzero(z):
        k=X.indices[X.indptr[t]:X.indptr[t+1]]
        assert G[np.ix_(k,k)].sum()==len(k)*(len(k)-1)
    mass=int(z.sum())
    return dict(free_nodes=len(G),forced=forced,edges=int(G.sum()//2),maximal_cliques=X.shape[0],
                priced_cliques=int(np.count_nonzero(z)),price_sha=hashlib.sha256(z.tobytes()).hexdigest(),
                integer_mass=mass,cap=mass//1000000+forced)
def exact(P,G,keep,forced):
    h=G[keep][:,keep]
    X=cliques(h)
    a=primal(P[keep],X,np.ones(keep.sum()))
    assert np.max(abs(a-np.round(a)))<1.e-6
    U=np.r_[forced,np.flatnonzero(keep)[a>.5]]
    z=close(h,X,len(forced))
    assert len(U)==z['cap'] and not G[U][:,U].any()
    return U,z
def calibration():
    # A cold, freely chosen 11x11 diamond plus triangular corners tests the exact pipeline.
    D=8+11*np.sqrt(.5)
    i,j=np.indices((11,11)).reshape(2,-1)-5
    T=np.c_[D/2+(i+j)*np.sqrt(.5),D/2+(i-j)*np.sqrt(.5),np.full(i.size,np.pi/4)]
    P=np.r_[hexhost(D),T]
    U,z=exact(P,mesh(P),np.ones(len(P),bool),np.empty(0,int))
    assert len(U)==233 and (U>=900).sum()==121
    return dict(side=D,certificate=z,hard=audit(root/'calibration',P[U],D+1e-5,D))
def paid(mode):
    P,G,S=single(.96,.28,0)
    # Right-hand three seats replaced by matching next positive ranks in the control.
    if mode=='one':S=np.r_[S[:3],S[:3]-1]
    assert len(S)==6 and not G[S][:,S].any()
    K=allowed(G,S)
    if mode=='one':K&=P[:,2]>=0
    U,proof=exact(P,G,K,S)
    kept=U[U<900]
    A=U[P[U,2]>0];B=U[P[U,2]<0]
    # Extend retained upright choices to a real 225-seat substrate.
    k=allowed(G[:900,:900],kept)
    M=cliques(G[:900,:900][k][:,k])
    xy=P[:900,:2][k]
    bias=((xy-C/2)*(xy-np.floor(xy+.5))).sum(1)/8
    Z=primal(P[:900][k],M,1.+.0002*bias)
    assert np.max(abs(Z-np.round(Z)))<1.e-6
    H=np.r_[kept,np.flatnonzero(k)[Z>.5]]
    assert len(H)==225 and not G[H][:,H].any() and len(set(H%225))==225
    left=G[H][:,A].any(1);right=G[H][:,B].any(1)
    assert int((left|right).sum())==225-len(kept)
    assert not G[A][:,B].any()
    pairs=sat_pairs(P,P,np.repeat(S[:3],3),np.tile(S[3:],3)).reshape(3,3)
    if mode=='joint':
       assert np.count_nonzero(abs(pairs)<1e-9)==5
       assert np.count_nonzero(P[A,0]>C/2)>0 and np.count_nonzero(P[B,0]>C/2)>0
    return dict(certificate=proof,npositive=len(A),nnegative=len(B),upright=len(kept),bridge_sat=pairs.tolist(),
          cross_conflicts=int(G[P[:,2]>0][:,P[:,2]<0].sum()) if mode=='joint' else 0,
          plus_beyond_midline=int((P[A,0]>C/2).sum()),phase_indices=U.tolist(),host_indices=H.tolist(),
          cost_positive=int(left.sum()),cost_negative=int(right.sum()),both=H[left&right].tolist(),
          net=len(U)-len(H),host=audit(root/(mode+'_host'),P[H]),hard=audit(root/mode,P[U]))
def broad(c,s):
    P,G,S,ph=chart(c,s)
    D=dict(c=c,s=s,phases=ph,nodes=len(P))
    # Mix all independently: no fixed hand, no imposed cut, no frozen axial terrain.
    for name,f in [('clear',np.empty(0,int)),('brace',S[0])]:
       assert not G[f][:,f].any()
       k=allowed(G,f)
       H=G[k][:,k]
       D[name]=close(H,cliques(H),len(f))
       assert D[name]['cap']<241
    return D
def main():
    report=dict(v20_sha=V20,W=W,workbox=C,seed=0,stochastic=False)
    report['calibration']=calibration()
    for name in ('one','joint'):
        part=paid(name)
        print(name,part['hard']['n'],part['upright'],part['npositive'],part['nnegative'],part['cost_positive'],part['cost_negative'],len(part['both']),flush=True)
        report[name]=part
    for key,c,s in [('shallow',24/25,7/25),('steeper',12/13,5/13)]:
        part=broad(c,s)
        print(key,part['clear']['cap'],part['brace']['cap'],flush=True)
        report[key]=part
    out=root/'receipt.json'
    out.write_text(json.dumps(report,sort_keys=True,separators=(',',':'),allow_nan=False)+'\n')
    print(sha(out),'process_seconds',process_time()-tick,'peak_RSS_KiB',resource.getrusage(0).ru_maxrss)
if __name__=='__main__':main()

