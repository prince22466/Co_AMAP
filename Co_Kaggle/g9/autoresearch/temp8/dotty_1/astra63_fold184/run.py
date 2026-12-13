"""182 to 184: split hinge and staggered returns. Local hard counts only, no submission."""
import os
for name in ['OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS','OMP_NUM_THREADS']:os.environ[name]='1'
from time import process_time
tick=process_time()
import numpy as np,csv,json,hashlib
from pathlib import Path
from ..ultra_318.strike import verts,sat_pairs,V20
from ..ultra_58_phasehub.core import audit_control
from scipy.spatial import cKDTree
W=13.995
L=13.970916436214738
def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()
pins={'submission_13.csv':'ecadd035ce47f529b11fcf64a8e96d741617e8d397a5e2d62da9e6faf6680616',
      'autoresearch/common/official_v20.ipynb':V20}
source_csv=next(p for p in (Path('submission_13.csv'),Path('submissions/submission_13.csv')) if p.is_file())
assert all(sha(source_csv if k=='submission_13.csv' else k)==v for k,v in pins.items())
def donor(n):
    assert n in (182,)
    q=np.array([[float(r[k])for k in('x','y','angle')] for r in csv.DictReader(source_csv.open()) if r['n']==str(n)])
    q[:,:2]-=verts(q).min((0,1))
    q[:,2]=(q[:,2]+np.pi/4)%(np.pi/2)-np.pi/4
    return q
np.set_printoptions(precision=6,suppress=True,linewidth=150)
q=donor(182)
C=13.994992
D=C-L
ii=np.arange(len(q))
a=np.abs(q[:,2])<1e-4
J=ii[(q[:,0]<5)&(q[:,1]>7.)]
Z=q.copy()
m=(q[:,0]>5)&(q[:,1]>6)
Z[m,:2]+=D
host=np.delete(Z,J,axis=0)
HT=np.delete(ii,J)
def clash(A,B,eps=1.e-6):
  i,j=np.where(np.sum((A[:,None,:2]-B[None,:,:2])**2,-1)<(1.415+eps)**2)
  v=sat_pairs(A,B,i,j)
  return np.c_[i[v<eps],j[v<eps],v[v<eps]]
def conflicts(A,eps=-1.e-8):
 t=clash(A,A,eps)
 return t[t[:,0]<t[:,1]]
K=J[q[J,1]>9.]
lower=J[q[J,1]<=9.]
def turn(fold=True):
 U=Z.copy()
 U[K,1]+=D
 if fold:
    U[K,0]=C-9-Z[K,0]
    U[K,2]=-Z[K,2]
 return U
def valid(A,H,tol=1.e-10):
    T=cKDTree(A[:,:2]).sparse_distance_matrix(cKDTree(H[:,:2]),np.sqrt(2)+1e-8,output_type='coo_matrix')
    g=sat_pairs(A,H,T.row,T.col)
    keep=np.ones(len(A),bool)
    keep[T.row[g<-tol]]=False
    v=verts(A);keep&=np.minimum(v,C-v).min((1,2))>=-tol
    return keep
angles=np.array([0,q[114,2],q[135,2],q[149,2],q[150,2],-q[87,2],-q[114,2],-q[135,2],-q[149,2],np.pi/4])
def cross(A,B,same=False):
 # n.x=h equations. one hit from each old support line set.
 n,h,i=A;m,k,j=B
 p,r=np.nonzero(abs(n[:,0,None]*m[:,1]-n[:,1,None]*m[:,0])>1.e-6)
 if same:
  z=p<r;p=p[z];r=r[z]
 det=n[p,0]*m[r,1]-n[p,1]*m[r,0]
 x=(h[p]*m[r,1]-n[p,1]*k[r])/det
 y=(n[p,0]*k[r]-h[p]*m[r,0])/det
 ok=(x>=.499999)&(x<=4.50001)&(y>=6.5)&(y<=10.25)
 return x[ok],y[ok],i[p[ok]],j[r[ok]]
def normals(H,t,wall=True):
 a=H[:,2]
 u=np.c_[a,a+np.pi/2,np.full(len(a),t),np.full(len(a),t+np.pi/2)]
 u=np.c_[u,u+np.pi].ravel()
 n=np.c_[np.cos(u),np.sin(u)]
 i=np.arange(len(H)).repeat(8)
 h=np.einsum('ij,ij->i',H[i,:2],n)+.5*(1+np.abs(np.cos(a[i]-t))+np.abs(np.sin(a[i]-t)))
 if wall:
  n=np.r_[n,[[1.,0.]]];h=np.r_[h,.5*(abs(np.cos(t))+abs(np.sin(t)))];i=np.r_[i,-1]
 return n,h,i
def compress(X):
 return X[np.sort(np.unique(np.round(X,9),axis=0,return_index=True)[1])]
def menu(H,R=None):
 I=(H[:,0]<6)&(H[:,1]>5.2)&(H[:,1]<11.6)
 A=H[I];B=A if R is None else R
 U=[]
 for t in angles:
  x,y,i,j=cross(normals(A,t),normals(B,t,R is None),R is None)
  P=np.c_[x,y,np.full(len(x),t)]
  ok=np.ones(len(P),bool)
  for G,r in ((A,i),(B,j)):
   mask=np.flatnonzero(r>=0)
   sat=sat_pairs(P,G,mask,r[mask])
   ok[mask]&=abs(sat)<1.e-9
  P=compress(P[ok])
  U.append(P[valid(P,H)])
 return np.vstack(U)
def graph(P):
 T=cKDTree(P[:,:2])
 bad=np.zeros((len(P),len(P)),bool)
 for k in range(0,len(P),128):
  U=cKDTree(P[k:k+128,:2]).sparse_distance_matrix(T,1.415,output_type='coo_matrix')
  i,j=U.row+k,U.col
  m=i<j;i=i[m];j=j[m]
  e=sat_pairs(P,P,i,j)<-1.e-10
  i=i[e];j=j[e]
  bad[i,j]=bad[j,i]=True
 return bad
def bits(v):
 while v:
  x=v&-v
  yield x.bit_length()-1
  v-=x
def bv(v):return int.from_bytes(np.packbits(v,bitorder='little'),'little')
def best(B,cap=30000):
 n=len(B);G=~B.copy();np.fill_diagonal(G,False)
 order=np.argsort(G.sum(1),kind='stable')
 G=[bv(w)for w in G[np.ix_(order,order)]]
 best=[];nodes=0
 def rec(P,t):
  nonlocal nodes,best
  nodes+=1
  if nodes>cap:return
  rem=P;C=[]
  while rem:
   Q=rem;col=0
   while Q:
    x=Q&-Q;v=x.bit_length()-1
    Q&=~G[v];Q^=x;rem^=x;col|=x
   C.append(col)
  while C and len(t)+len(C)>len(best):
   for j in bits(C.pop()):
    if len(t)+1>len(best):best=t+[j]
    if P&G[j]:rec(P&G[j],t+[j])
    P^=1<<j
 rec((1<<n)-1,[])
 return order[best],nodes
def grid(P):
 n=len(P)
 # exact finite SAT using only the menu's registered bearings
 c=np.cos(P[:,2]);s=np.sin(P[:,2]);x,y=P[:,:2].T
 G=[]
 for k in range(0,n,128):
  X,Y=x[k:k+128,None]-x,y[k:k+128,None]-y
  u,v=c[k:k+128,None],s[k:k+128,None]
  H=.5*(1+abs(u*c+v*s)+abs(v*c-u*s))
  ok=np.maximum(np.maximum(abs(u*X+v*Y),abs(-v*X+u*Y)),np.maximum(abs(c*X+s*Y),abs(-s*X+c*Y)))>=H-1.e-10
  G.extend(map(bv,ok))
 return G
def dominate(G):
 keep=[];parent=np.full(len(G),-1)
 for i in sorted(range(len(G)),key=lambda i:-G[i].bit_count()):
  for j in keep:
   if not G[i]&~G[j]:parent[i]=j;break
  else:keep.append(i)
 return keep,parent
def audit(out,X,W=W):
    # Positive margins while preserving side-one squares.
    Z=np.c_[X[:,:2]*(1+2.e-7)+1.e-6,X[:,2]]
    i,j=np.triu_indices(len(Z),1)
    raw=sat_pairs(X,X,i,j)
    p=sat_pairs(Z,Z,i,j);V=verts(Z);wall=np.minimum(V,W-V).min()
    assert raw.min()>-1e-10 and p.min()>1.9e-7 and wall>2.e-7
    rec=audit_control(out,Z,W)
    assert rec['n']==len(Z) and len(rec['routes'])==4 and rec['side']<W
    return dict(n=len(Z),upright=int((abs(Z[:,2])<1e-8).sum()),pairs=len(i),
        nominal_min=raw.min(),min_sat=p.min(),min_wall=wall,
        v20=rec,sha256=sha(out/rec['file']))

root=Path(__file__).parent
def limb(fold):
 name='fold' if fold else 'straight'
 U=turn(fold);H=np.delete(U,lower,axis=0)
 raw=conflicts(U)
 S=U[lower];S=S[valid(S,H)]
 P=compress(np.r_[S,menu(H)])
 Q=compress(np.r_[P,menu(H,P)])
 assert np.all(valid(Q,H))
 bins=[];retained=[]
 for arm in (Q[Q[:,0]<2.25],Q[Q[:,0]>=2.25]):
    G=grid(arm);keep,par=dominate(G)
    # A vertex dominated within this arm can be replaced in any arm clique.
    assert all(not G[i]&~G[t]for i,t in enumerate(par) if t!=-1)
    A=arm[keep];retained.append(A)
    ids,nodes=best(graph(A))
    assert nodes<30000
    bins.append(dict(n=len(arm),nondominated=len(keep),upper=len(ids),nodes=nodes))
 # Do not presume the two independently optimized arms are compatible.
 # Try the two finite return menus under exactly the same caps.
 options=[]
 for pool in (P,np.vstack(retained)):
    ids,nodes=best(graph(pool),cap=50000)
    options.append((pool[ids],nodes))
 seats=max(options,key=lambda b:len(b[0]))[0]
 assert len(seats)==sum(x['upper']for x in bins)
 R=np.r_[H,seats]
 # The selected poses were generated nominally. Test every wall and pair,
 # before and after the conservative center padding used for the four parsers.
 record=dict(host=audit(root/(name+'_host'),H),physical=audit(root/name,R),
    crown_phase='mirrored' if fold else 'straight',old_collision_rows=raw.tolist(),
    survivors_alone=len(S),primary=len(P),full=len(Q),pod_stats=bins,
    combined_trials=[(len(v),n)for v,n in options],returned=seats.tolist(),
    nominal_uprights=int((np.abs(R[:,2])<1e-8).sum()),gap=184-len(R))
 print(name,len(R),record['physical']['v20']['side'],bins,len(P),len(Q))
 return record

if __name__=='__main__':
 assert len(q)==182 and abs(verts(q).max()-L)<1.e-10
 assert [len(J),len(K),len(lower),len(host)]==[30,21,9,152]
 assert a[J].sum()==9 and a[K].sum()==9
 result=dict(pins=pins,L=L,W=W,C=C,hinge_ids=lower.tolist(),crown=K.tolist(),
       upper_bank_shift=D,angles=angles.tolist(),released=J.tolist(),
       narrow_left_post_pitch=C-13,
       original=audit(root/'source',q),opened=audit(root/'opened',Z),
       straight=limb(False),fold=limb(True))
 f=root/'receipt.json'
 f.write_text(json.dumps(result,sort_keys=True,allow_nan=False,indent=2)+'\n')
 print(sha(f),'CPU',process_time()-tick)

