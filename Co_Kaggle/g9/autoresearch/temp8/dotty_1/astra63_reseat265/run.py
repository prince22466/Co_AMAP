"""265: opposed seat reset. Local hard counts only, no submission."""
import os
for name in ['OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS','OMP_NUM_THREADS']:os.environ[name]='1'
from time import process_time
tick=process_time()
import numpy as np,csv,json,hashlib
from pathlib import Path
from ..ultra_318.strike import verts,sat_pairs,V20
from ..ultra_58_phasehub.core import audit_control
from scipy.spatial import cKDTree
W=16.77317459305204
L=16.772168302260265
source_csv=next(p for p in (Path('submission_13.csv'),Path('submissions/submission_13.csv')) if p.is_file())
def sha(path):return hashlib.sha256((source_csv if str(path)=='submission_13.csv' else Path(path)).read_bytes()).hexdigest()
pins={'submission_13.csv':'ecadd035ce47f529b11fcf64a8e96d741617e8d397a5e2d62da9e6faf6680616',
      'autoresearch/common/official_v20.ipynb':V20}
assert all(sha(k)==v for k,v in pins.items())
def donor(n):
    assert n==264
    q=np.array([[float(r[k])for k in('x','y','angle')] for r in csv.DictReader(source_csv.open()) if r['n']==str(n)])
    q[:,:2]-=verts(q).min((0,1))
    q[:,2]=(q[:,2]+np.pi/4)%(np.pi/2)-np.pi/4
    return q
np.set_printoptions(precision=6,suppress=True,linewidth=150)
q=donor(264)
C=W-7e-6
def sat(H,P):
    i,j=np.indices((len(H),len(P)))
    return sat_pairs(H,P,i.ravel(),j.ravel()).reshape(len(H),len(P))


D=C-L
assert D>0
Q=q+[.5*D,.5*D,0]
def scope(ids):
    hold=np.setdiff1d(np.arange(len(Q)),ids)
    return Q[hold],hold
def blockers(X):
    return [np.flatnonzero(g<-1.e-9)for g in sat(X,Q)]


def north(t):
  c,s=np.cos(t),np.sin(t);g=.5*(1+c+s)
  x=Q[32,0]-g
  a=Q[20,2]; p=.5*(1+abs(np.sin(t-a))+abs(np.cos(t-a)))
  y=Q[20,1]+((x-Q[20,0])*np.sin(a)-p)/np.cos(a)
  return [x,y,t]


def relay(switch=True, th=0.):
    H=Q.copy()
    H[[172,173,174,175],1]=Q[171,1]+np.arange(1,5)
    H[[87,91],0]=Q[94,0]
    H[[87,91],1]=Q[94,1]-np.arange(2,0,-1)
    H[[87,91],2]=0.
    H[18]=north(th)
    if switch:H[[31,32],1]=H[175,1]+np.arange(2,4)
    T=np.array([H[31,0],H[175,1]+1,0.])
    return np.vstack((H,T))


P=[79,86,40,48]
N=[24,29,5,15,16,23]
def proto(switch):
 H=relay(switch,Q[18,2])
 keep=np.setdiff1d(np.arange(264+int(switch)),P+N)
 F=H[keep]
 assert np.min(sat(F,F)+np.eye(len(F))*10)>-1.e-10
 return F


def legal(X,H):
    m=sat(X,H).min(1)>=-1.e-10
    m&=np.minimum(X[:,:2],C-X[:,:2]).min(1)>=.5*(abs(np.cos(X[:,2]))+abs(np.sin(X[:,2])))-1.e-10
    return m
def cross(A,B,same=False):
 # n.x=h equations. one hit from each old support line set.
 n,h,i=A;m,k,j=B
 p,r=np.nonzero(abs(n[:,0,None]*m[:,1]-n[:,1,None]*m[:,0])>1.e-6)
 if same:
  z=p<r;p=p[z];r=r[z]
 det=n[p,0]*m[r,1]-n[p,1]*m[r,0]
 x=(h[p]*m[r,1]-n[p,1]*k[r])/det
 y=(n[p,0]*k[r]-h[p]*m[r,0])/det
 ok=(x>=.499999)&(x<=C-.499999)&(y>=.499999)&(y<=C-.499999)
 return x[ok],y[ok],i[p[ok]],j[r[ok]]
def normals(H,t,wall=True):
 a=H[:,2]
 u=np.c_[a,a+np.pi/2,np.full(len(a),t),np.full(len(a),t+np.pi/2)]
 u=np.c_[u,u+np.pi].ravel()
 n=np.c_[np.cos(u),np.sin(u)]
 i=np.arange(len(H)).repeat(8)
 h=np.einsum('ij,ij->i',H[i,:2],n)+.5*(1+np.abs(np.cos(a[i]-t))+np.abs(np.sin(a[i]-t)))
 if wall:
  n=np.r_[n,[[1.,0.],[0.,1.],[-1.,0.],[0.,-1.]]];h=np.r_[h,.5*(abs(np.cos(t))+abs(np.sin(t)))-np.array([0,0,C,C])];i=np.r_[i,[-1]*4]
 return n,h,i
def compress(X):
 return X[np.sort(np.unique(np.round(X,9),axis=0,return_index=True)[1])]
def menu(H,angles):
 R=None
 I=np.arange(len(H))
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
  U.append(P[legal(P,H)])
 return np.vstack(U)

def advance(P,both=True):
    c=np.cos(P[:,2]);s=np.sin(P[:,2]);h=np.c_[c,s,np.zeros(len(P))]
    j=np.c_[s,-c,np.zeros(len(P))]
    return np.vstack([P+h,P-h,P+j,P-j])



import resource
def mesh(P):
    K=cKDTree(P[:,:2]).query_pairs(1.415,output_type='ndarray')
    i,j=K.T
    z=sat_pairs(P,P,i,j)<-1.e-10
    G=np.zeros((len(P),len(P)),bool)
    G[i[z],j[z]]=G[j[z],i[z]]=True
    return G

def pick(P,G):
  # Maximum independent set via bit-parallel branching on color classes.
  A=~G;np.fill_diagonal(A,False)
  adj=[int.from_bytes(x,'little')for x in np.packbits(A,axis=1,bitorder='little')]
  solution=[]
  visited=0
  def search(part,C):
    nonlocal solution,visited
    visited+=1
    if len(part)>len(solution):solution=part
    if C.bit_count()+len(part)<=len(solution):return
    groups=[]
    while C:
      d=C;r=0
      while d:
        l=d&-d; i=l.bit_length()-1
        C^=l; r|=l;d^=l; d&=~adj[i]
      groups.append(r)
    if len(groups)+len(part)<=len(solution):return
    C=sum(groups)
    while groups:
       if len(groups)+len(part)<=len(solution):return
       d=groups.pop()
       while d:
         l=d&-d; i=l.bit_length()-1
         C^=l; d^=l
         search(part+[i],C&adj[i])
  search([],(1<<len(P))-1)
  return solution,visited


def local(H,I,angles,lo=-.51,hi=.51):
   lo=Q[I,:2].min(0)+lo;hi=Q[I,:2].max(0)+hi
   near=H[(np.minimum(H[:,:2]-lo,hi-H[:,:2]).min(1)>-1.42)]
   def keep(P):
      return P[(np.minimum(P[:,:2]-lo,hi-P[:,:2]).min(1)>=-1.e-10)&legal(P,near)]
   P=compress(np.r_[keep(Q[I]),keep(menu(near,angles))])
   steps=[len(P)]
   for _ in range(2):
      P=compress(np.r_[P,keep(advance(P))]);steps.append(len(P))
   assert legal(P,H).all()
   P=P[np.argsort(-np.linalg.norm(P[:,None,:]-Q[I][None,:,:],axis=-1).min(1),kind='stable')]
   G=mesh(P)
   sel,visited=pick(P,G)
   return steps,len(sel),visited,P[sel]
basis=np.array([0,Q[5,2],Q[18,2],Q[24,2],Q[29,2],Q[87,2],Q[86,2],Q[97,2],-Q[97,2]])


# Unit centers measured in J; (cos,sin) and perpendicular in D.
J=3200000
D=100000
def stamps(sw,bank):
  H=relay(sw,Q[18,2])
  take=np.setdiff1d(np.arange(264+int(sw)),P+N+[27,28])
  take=take[(H[take,1]<9.50) if bank==0 else (H[take,1]>6.5)]
  return np.c_[take,np.rint(H[take,:2]*J).astype(np.int64),np.rint(np.c_[np.cos(H[take,2]),np.sin(H[take,2])]*D).astype(np.int64)]
def tiles(k):
  q=np.arange(1,2*k,2,dtype=np.int64)
  den=4*k*k+q*q
  c=((4*k*k-q*q)*D+den//2)//den
  s=(4*k*q*D+den//2)//den
  h=(J//2)-((J+2*k-1)//(2*k))-J//100000*2
  return c,s,h
def cover(F,b,k,r,A,bank):
  h=J//(2*r)
  c,s,h1=tiles(k)
  h0=J//2-b-J//100000*2
  if A is None:
    x=np.arange(h,17*J,2*h)
    cuts=[0,8*J,112*J//10,17*J]
    y=np.arange(h+cuts[bank],cuts[bank+1],2*h)
    I=np.stack(np.meshgrid(x,y),axis=-1).reshape(-1,2)
    I=I[(np.minimum(I,167740*J//10000-I).min(1)+h>=J//2)]
  else:
    I=(A[:,None,:]+h*np.array([[-1,-1],[1,-1],[-1,1],[1,1]])).reshape(-1,2)
  x=I[:,0]; y=I[:,1]
  keep=np.ones(len(x),bool)
  for _,u,v,a,t in F:
    # Each free unit contains a radius 0.5 disk; account for cell and held uncertainty.
    keep&=(abs(u-x)+h)**2+(abs(v-y)+h)**2>=(J-b)**2
  I=I[keep]; n_disk=len(I)
  live=np.ones((len(I),k),bool)
  for _,u,v,a,t in F:
    near=np.flatnonzero((abs(I[:,0]-u)<2*J)&(abs(I[:,1]-v)<2*J))
    dx=I[near,0,None]-u;dy=I[near,1,None]-v
    cross=abs(c*a+s*t)+abs(c*t-s*a)
    p=np.maximum(abs(dx*a+dy*t),abs(dx*t-dy*a))+(abs(a)+abs(t))*h
    q=np.maximum(abs(dx*c+dy*s),abs(dx*s-dy*c))+(c+s)*h
    live[near]&=(D*p>=h0*(a*a+t*t)+h1*cross)|(D*q>=h0*cross+h1*(c*c+s*s))
  m=live.any(1)
  return I[m],live[m],n_disk
def edges(I,live,k,r):
  c,s,h=tiles(k)
  n=len(I); E=np.zeros((n,n),bool)
  minch=np.zeros((n,k),np.int64)
  # Cache rows of repeated angle subsets, using batches for storage.
  T=abs(c[:,None]*c+s[:,None]*s)+abs(c[:,None]*s-s[:,None]*c)
  for i,q in enumerate(live):minch[i]=T[q].min(0)
  del T
  support=h*(c*c+s*s+minch)
  u=J//r
  for i in range(0,n,64):
    x=I[i:i+64,None,0]-I[None,:,0]; y=I[i:i+64,None,1]-I[None,:,1]
    d=(abs(x)+u)**2+(abs(y)+u)**2
    e=d>=2*J*J
    a,b=np.where((d>=J*J)&~e)
    batch=max(8,160000//k)
    for start in range(0,len(a),batch):
      j,l=a[start:start+batch],b[start:start+batch]
      p=x[j,l,None];q=y[j,l,None]
      dot=np.maximum(abs(p*c+q*s),abs(p*s-q*c))+(c+s)*u
      e[j,l]=((dot*D>=support[l])&live[i+j]).any(1)
    E[i:i+64]=e
  return E|E.T

def clique4(E):
  # Enumerate increasing quadruples, retaining every participating center cell.
  adj=[int.from_bytes(bytes(z),'little') for z in np.packbits(E,bitorder='little',axis=1)]
  flags=0;count=0
  for i,g in enumerate(adj):
    g&=~((2<<i)-1)
    while g:
      u=g&-g;g^=u;y=g&adj[u.bit_length()-1]
      while y:
        v=y&-y;y^=v;w=y&adj[v.bit_length()-1]
        if w:
          flags|=(1<<i)|u|v|w;count+=w.bit_count()
  return count,[i for i in range(len(E))if (flags>>i)&1]

def c5flag(E,order=5):
  # keep every cell in at least one potential 5-clique
  n=len(E)
  adj=[int.from_bytes(bytes(z),'little') for z in np.packbits(E,bitorder='little',axis=1)]
  flags=0;nodes=0
  def pick(u,l):
    nonlocal nodes
    nodes+=1
    if nodes>500000:raise ValueError(nodes)
    # greedy color neighborhoods
    sets=[]
    while u:
      r=u;m=0
      while r:
        z=r&-r;u^=z;r^=z;m|=z;r&=~adj[z.bit_length()-1]
      sets.append(m)
    if len(sets)<l:return 0
    u=sum(sets)
    while len(sets)>=l:
      z=sets.pop()
      while z:
        r=z&-z;z^=r;u^=r
        v=u&adj[r.bit_length()-1]
        if v:
          if l==2:return r|(v&-v)
          w=pick(v,l-1)
          if w:return r|w
    return 0
  for i,s in enumerate(adj):
    if (flags>>i)&1:continue
    r=pick(s,order-1)
    if r:flags|=r|(1<<i)
  return [i for i in range(len(E))if (flags>>i)&1],nodes


def groups(A):
  i=np.where(A[:,0]<2*J,0,np.where(A[:,0]<28*J//10,1,np.where(A[:,0]>=375*J//100,4,np.where(A[:,1]>=102*J//10,3,2))))
  return [np.flatnonzero(i==j) for j in range(5)]


def proof(F,bank,sw):
  A=None; log=[]
  for t in range([5,3,1][bank]):
    k=128<<t;r=20<<t
    I,L,n=cover(F,3300,k,r,A,bank)
    if bank==0:
      E=edges(I,L,k,r); ncl,ids=clique4(E)
      log.append([r,k,n,len(I),ncl,len(ids)])
    elif bank==2 or t==0:
      E=edges(I,L,k,r)
      ids,nodes=c5flag(E,5 if bank==1 else 4-int(sw))
      log.append([r,k,n,len(I),nodes,len(ids)])
    else:ids=np.arange(len(I))
    if not len(ids):return log
    if bank!=1:
      A=I[ids];continue
    A=I[ids];L=L[ids]
    G=groups(A)
    if t==0:
      diam=[int(np.sum((np.ptp(A[g],axis=0)+J//r)**2))for g in G]
      assert max(diam)<J*J
      log.append(['diam2',diam])
    else:assert not len(G[4])
    B=np.concatenate(G[:4])
    for chunks in (2,4):
      i,j=np.where(L[B].reshape(len(B),chunks,k//chunks).any(2))
      M=L[B[i]]&(np.arange(k)[None,:]//(k//chunks)==j[:,None])
      E=edges(A[B[i]],M,k,r)
      # A valid four-tuple must have one member from each remaining class.
      u=groups(A[B[i]])
      active=np.ones(len(E),bool)
      while True:
        old=active.sum()
        for g in u[:4]:
          good=E[:,g[active[g]]].any(1);good[g]=True
          active&=good
        if old==active.sum():break
      ix=np.flatnonzero(active)
      sel,nodes=c5flag(E[ix][:,ix],4)
      ix=ix[sel]
      log.append([r,k,chunks,len(i),nodes,len(ix)])
      if not len(ix):return log
      valid=np.zeros_like(L);np.logical_or.at(valid,B[i[ix]],M[ix])
      B=np.flatnonzero(valid.any(1)); L=valid
    A=A[B]
  raise ValueError(log)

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


def arm(name,sw):
  H=relay(sw,Q[18,2])[:264+int(sw)]
  g=sat(H,H)
  conflicts=[[int(i),int(j),g[i,j]]for i,j in zip(*np.where(np.triu(g<-1.e-9,1)))]
  keep=np.setdiff1d(np.arange(len(H)),P+N)
  F=proto(sw);out=[F]
  d=dict(held_order=keep.tolist(),changed={str(i):v.tolist()for i,v in enumerate(H)if i==264 or np.max(abs(v-Q[i]))>1e-8},clashes=conflicts)
  for tag,I in [('south',P),('northwest',N)]:
    steps,count,nodes,X=local(F,I,basis)
    out.append(X)
    d[tag]=dict(steps=steps,count=count,nodes=nodes,poses=X.tolist())
  A=np.vstack(out)
  d['hard']=audit(root/name,A)
  assert len(A)==262
  d['counts_free27_28']=[int(z)for z in np.histogram(np.r_[A[len(F):,1],H[[27,28],1]],bins=[0,8,11.2,17])[0]]
  d['proof']=[proof(stamps(sw,bank),bank,sw)for bank in range(3)]
  return d
def main():
  paths=[[174,165,156,147,138],[31,176,184,192,200,208,216,224,232,240,248,256],[31,177,185,193,201,209,217,225,233,241,249,257],[174,173,172,87,39],[174,173,172,87,91,94],[31,32,18,20]]
  g=sat(Q,Q)
  assert all(abs(g[i,j])<1e-8 for path in paths for i,j in zip(path,path[1:]))
  d=dict(pins=pins,seed=0,stochastic=False,load_paths=paths,south=P,northwest=N,material=W,workbox=C,donor_side=L,
    source=audit(root/'source',q,L+1e-5,L),reset=arm('reset',True),held=arm('held',False))
  p=root/'receipt.json';p.write_text(json.dumps(d,sort_keys=True,separators=(',',':'),allow_nan=False)+'\n')
  for tag in ['reset','held']:print(tag,d[tag]['hard']['n'],d[tag]['counts_free27_28'],d[tag]['proof'])
  print(sha(p),'CPU',process_time()-tick,'RSS',resource.getrusage(0).ru_maxrss)
if __name__=='__main__':main()

