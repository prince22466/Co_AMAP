"""212: linked vacancy. Local hard counts only, no submission."""
import os
for name in ['OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS','OMP_NUM_THREADS']:os.environ[name]='1'
from time import process_time
tick=process_time()
import numpy as np,csv,json,hashlib
from pathlib import Path
from ..ultra_318.strike import verts,sat_pairs,V20
from ..ultra_58_phasehub.core import audit_control
from scipy.spatial import cKDTree
W=14.999
L=14.993549626299451
source_csv=next(p for p in (Path('submission_13.csv'),Path('submissions/submission_13.csv')) if p.is_file())
def sha(path):return hashlib.sha256((source_csv if str(path)=='submission_13.csv' else Path(path)).read_bytes()).hexdigest()
pins={'submission_13.csv':'ecadd035ce47f529b11fcf64a8e96d741617e8d397a5e2d62da9e6faf6680616',
      'autoresearch/common/official_v20.ipynb':V20}
assert all(sha(k)==v for k,v in pins.items())
def donor(n):
    assert n==211
    q=np.array([[float(r[k])for k in('x','y','angle')] for r in csv.DictReader(source_csv.open()) if r['n']==str(n)])
    q[:,:2]-=verts(q).min((0,1))
    q[:,2]=(q[:,2]+np.pi/4)%(np.pi/2)-np.pi/4
    return q
np.set_printoptions(precision=6,suppress=True,linewidth=150)
q=donor(211)
C=W-7e-6
def sat(H,P):
    i,j=np.indices((len(H),len(P)))
    return sat_pairs(H,P,i.ravel(),j.ravel()).reshape(len(H),len(P))


D=C-L
assert D>0
Q=q+[.5*D,.5*D,0]


left=[11,12,136,174,178,104,106,108,187]
right=[140,141,172,175,163,105,107,185,162]
live=left+right
post=np.setdiff1d(np.arange(len(Q)),live)



def base(lower=True):
 X=Q.copy()
 if lower:X[7:11,1]=Q[138,1]-2+np.arange(4)
 return X


X=base()
iH=post[(X[post,0]<4.55)&(X[post,1]>2.5)]
H=X[iH]
bottom=np.array([Q[4,0]+1,X[10,1]+1,0.])
top=np.array([Q[103,0]-1,Q[103,1],0.])


from scipy.spatial import cKDTree
def gage(X,A,H=Q,neighbors=12):
   k=min(neighbors,len(H))
   _,I=cKDTree(H[:,:2]).query(X,k=k)
   O=H[I]
   A=A[:,None]
   dx=X[:,None,0]-O[:,:,0];dy=X[:,None,1]-O[:,:,1]
   a=O[:,:,2]
   c=np.cos(a);s=np.sin(a);u=np.cos(A);v=np.sin(A)
   cross=abs(c*u+s*v)+abs(c*v-s*u)
   on=(np.maximum(abs(c*dx+s*dy),abs(c*dy-s*dx))*2-1)/cross
   tn=np.maximum(abs(u*dx+v*dy),abs(u*dy-v*dx))*2-cross
   wall=np.minimum(X,C-X).min(1)*2/(abs(u)+abs(v))[:,0]
   return np.minimum(wall,np.maximum(on,tn).min(1))
def coarse():
   r=np.arange(0.,15.,.025)
   X=np.stack(np.meshgrid(r,r),axis=-1).reshape(-1,2)
   d=cKDTree(Q[:,:2]).query(X)[0]
   X=X[(d>.74)&(np.minimum(X,C-X).min(1)>.25)]
   S=np.array([gage(X,np.full(len(X),t))for t in np.arange(32)*np.pi/64])
   i=np.argsort(S.max(0))[::-1]
   V=[]
   for j in i:
     if V and np.min(np.linalg.norm(X[V]-X[j],axis=1))<.45:continue
     V.append(j)
     if len(V)>20:break
   return np.c_[X[V],S[:,V].argmax(0)*np.pi/64,S[:,V].max(0)]


def seg(A,B):
 # unsafe center y for rows x,theta in A against B
 delta=A[:,None,0]-B[None,:,0]
 alpha=A[:,None,2];beta=B[None,:,2];d=alpha-beta
 g=.5*(1+abs(np.cos(d))+abs(np.sin(d)))
 lo,hi=np.full_like(delta,-1000.,float),np.full_like(delta,1000.,float)
 for t in (alpha,beta):
  for c,s in [(np.cos(t),np.sin(t)),(-np.sin(t),np.cos(t))]:
   p=c*delta;zero=abs(s)<1e-10
   lo=np.maximum(lo,np.where(zero,np.where(abs(p)>=g-1e-10,1000.,-1000.),(-g-np.sign(s)*p)/np.maximum(abs(s),1e-15)))
   hi=np.minimum(hi,np.where(zero,1000.,(g-np.sign(s)*p)/np.maximum(abs(s),1e-15)))
 return lo+B[:,1],hi+B[:,1]


def menu():
 anchors=[0,Q[11,2],Q[108,2],Q[123,2]]
 raw=[]
 for j,I in enumerate([left,right]):
   xs=Q[I,0].tolist()
   if j==0:xs+=[Q[4,0]+1,Q[143,0]+1,Q[5,0]+1.0001]
   if j==1:xs+=[Q[103,0]-1,Q[139,0],Q[139,0]+.1601]
   for t in anchors:
      for x in xs:raw.append([x,0.,t])
 raw=np.array(raw)
 return raw[np.sort(np.unique(raw.round(8),axis=0,return_index=True)[1])]
def pack(hold,lower,upper,bank=192,roof=19,verb=False):
 A=menu()
 Cx=len(A)
 x0=np.vstack([hold,upper])
 lo,hi=seg(A,x0)
 la,ha=seg(A,A)
 la=np.c_[la,seg(A,lower[None,:])[0]-lower[1]]
 ha=np.c_[ha,seg(A,lower[None,:])[1]-lower[1]]
 seq=np.array([[Cx]],int);y=np.array([[lower[1]]])
 stop=upper[1]
 log=[];best=np.vstack((lower,upper))
 for depth in range(roof-2):
   n=len(y); Y=np.broadcast_to(y[:,-1:],(n,Cx)).copy()
   active=np.where(y[:,-1:]-y<1.416)[1]
   k0=active.min()
   for _ in range(50):
      h=Y.copy()
      for j in range(k0,y.shape[1]):
         D=Y-y[:,j:j+1]
         z=seq[:,j]
         a=la[:,z].T;b=ha[:,z].T
         Y=np.where((D>a+1.e-9)&(D<b-1.e-9),b+y[:,j:j+1],Y)
      for a,b in zip(lo.T,hi.T):
         Y=np.where((Y>a[None,:]+1.e-9)&(Y<b[None,:]-1.e-9),b[None,:],Y)
      if np.all(Y<=h+1e-10):break
   else:raise AssertionError('event convergence')
   ix,ic=np.where(Y<=stop+1e-10)
   if not len(ix):break
   al=Y[ix,ic]
   h1=np.vstack((A,lower))
   key=((ic*64+np.rint(h1[seq[ix,-1],0]*16).astype(int))*42+np.rint((al-y[ix,-1])*16).astype(int))
   srt=np.argsort(al,kind='stable')
   srt=srt[np.sort(np.unique(key[srt],return_index=True)[1])[:bank]]
   seq=np.c_[seq[ix[srt]],ic[srt]];y=np.c_[y[ix[srt]],al[srt]]
   log.append([len(ix),len(y),float(y[0,-1])])
   m=h1[seq[0]];m[:,1]=y[0]
   best=np.vstack((m,upper))
   if verb:print(depth,len(ix),len(y),y[0,-1])
 return best,log

J=3200000
D=100000
def stamps(AN=np.vstack([X[post],Q[[104,105]],top])):
  return np.c_[np.arange(len(AN)),np.rint(AN[:,:2]*J).astype(np.int64),np.rint(np.c_[np.cos(AN[:,2]),np.sin(AN[:,2])]*D).astype(np.int64)]
def tiles(k):
  q=np.arange(1,2*k,2,dtype=np.int64)
  den=4*k*k+q*q
  c=((4*k*k-q*q)*D+den//2)//den
  s=(4*k*q*D+den//2)//den
  h=(J//2)-((J+2*k-1)//(2*k))-J//100000*2
  return c,s,h
def cover(F,b,k,r,A,side=10000):
  h=J//(2*r)
  c,s,h1=tiles(k)
  h0=J//2-b-J//100000*2
  rad=J*side//20000; h1=h1*side//10000-J//100000*(side!=10000)
  if A is None:
    x=np.arange(h,15*J,2*h)
    
    y=np.arange(h+(105*J//10 if side==10000 else 0),15*J,2*h)
    I=np.stack(np.meshgrid(x,y),axis=-1).reshape(-1,2)
    I=I[(np.minimum(I,15*J-I).min(1)+h>=rad)]
  else:
    I=(A[:,None,:]+h*np.array([[-1,-1],[1,-1],[-1,1],[1,1]])).reshape(-1,2)
  x=I[:,0]; y=I[:,1]
  keep=np.ones(len(x),bool)
  for _,u,v,a,t in F:
    # Each free unit contains a radius 0.5 disk; account for cell and held uncertainty.
    keep&=(abs(u-x)+h)**2+(abs(v-y)+h)**2>=(J//2+rad-b-2)**2
  I=I[keep]; n_disk=len(I)
  live=(D*(np.minimum(I,15*J-I).min(1)+h)[:,None]>=h1*(c+s))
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




def upperproof():
 F=stamps();A=None;log=[]
 for i in range(3):
    k=128<<i; r=20<<i
    I,L,n=cover(F,6500,k,r,A)
    E=edges(I,L,k,r);ids,nodes=c5flag(E)
    log.append([r,k,n,len(I),nodes,len(ids)])
    if not ids:return log
    A=I[ids]
 raise ValueError(log)
def spareproof(Y,side=6800):
 A=None;F=stamps(Y); log=[]
 for i in range(6):
    k=64<<i;r=20<<i
    I,L,n=cover(F,1,k,r,A,side)
    log.append([r,k,n,len(I)])
    if not len(I):return log
    A=I
 raise ValueError(log)


def pocket():
 P=coarse()[:5]
 assert np.allclose(gage(P[:,:2],P[:,2],neighbors=len(Q)),P[:,3])
 U=P[0,:3].copy()
 xyz=np.stack(np.meshgrid(*([np.arange(-5,6)]*3)),axis=-1).reshape(-1,3)
 for i in range(7):
    G=U+xyz*np.array([.005,.005,.01])/(3**i)
    U=G[np.argmax(gage(G[:,:2],G[:,2]))]
 sample=min(float(gage(U[None,:2],U[None,2],Z,len(Z))[0]) for Z in [Q,X])
 return dict(coarse=P.tolist(),point=U.tolist(),sample=sample,strict_lower=sample-1e-6,
    upper=.685,raw_proof=spareproof(Q,6850),reset_proof=spareproof(X,6850))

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


def run():
 import resource
 assert abs(np.ptp(verts(q).reshape(-1,2),axis=0).max()-L)<1.e-10
 d=dict(target=W,workbox=C,donor_side=L,pins=pins,source=audit(root/'source',Q),reset=audit(root/'reset',X),
        beam=384,pocket=pocket(),top_proof=upperproof(),left=left,right=right,
        menu=menu()[:,[0,2]].tolist(),bottom=bottom.tolist(),top=top.tolist(),reset_dy=(X-Q)[7:11,1].tolist(),
        reset_blockers=[[(int(i),float(v)) for i,v in enumerate(gr) if v<-1.e-7] for gr in sat(np.vstack((bottom,top)),X)],arms={})
 for arm,keep in [('single',right[1:-1]),('dual',[])]:
   Z=np.vstack((H,Q[keep]))
   for s,t in [(0,0),(1,0),(0,1),(1,1)]:
      tag=arm+'_'+str(s)+str(t)
      U,log=pack(Z,bottom if s else Q[140],top if t else Q[187],384,19-len(keep))
      R=np.vstack((Q[keep],U))
      Y=np.vstack((X[post],R))
      assert len(Y)==211-s-t,(tag,len(Y))
      edges=[[(int(i),float(g)) for i,g in zip(live,gr) if g<-1.e-7] for gr in sat(R,Q[live])]
      keep_error=[float(np.min(np.abs(R-y).max(axis=1))) for y in Q[[104,105]]]
      if s and t:
         assert max(keep_error)<1.e-10
         omit={int(np.argmin(np.abs(R-y).max(axis=1)))for y in (Q[104],Q[105],bottom,top)}
         rest=np.delete(R,list(omit),axis=0)
         assert len(omit)==4 and (rest[:,1]<10.5).sum()==8 and (rest[:,1]>10.5).sum()==4
      d['arms'][tag]=dict(keep=keep,returned=R.tolist(),vs_live=edges,frontier=log,teeth_error=keep_error,
                           audit=audit(root/tag,Y))
      print(tag,len(R),len(Y),d['arms'][tag]['audit']['v20']['side'])
 p=root/'receipt.json'
 p.write_text(json.dumps(d,sort_keys=True,separators=(',',':'),allow_nan=False)+'\n')
 print(sha(p),'CPU',process_time()-tick,'peak RSS KiB',resource.getrusage(0).ru_maxrss)
if __name__=='__main__':run()

