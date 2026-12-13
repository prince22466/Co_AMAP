"""184: opposing grain switch. Local hard counts only, no submission."""
import os
for name in ['OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS','OMP_NUM_THREADS']:os.environ[name]='1'
from time import process_time
tick=process_time()
import numpy as np,csv,json,hashlib
from pathlib import Path
from ..ultra_318.strike import verts,sat_pairs,V20
from ..ultra_58_phasehub.core import audit_control
from scipy.spatial import cKDTree
W=13.9999
L=13.999580178736272
def locate(path):
    name=str(path)
    return Path('submissions')/name if name=='submission_13.csv' else (Path(__file__).resolve().parent.parent/name.removeprefix('dotty_1/') if name.startswith('dotty_1/') else Path(path))
def sha(path):return hashlib.sha256(locate(path).read_bytes()).hexdigest()
pins={'dotty_1/astra63_recoverbound298/verifier.py':'240edc7168aacb4705d88a492b9ff98f24a61375ad6426e11005fe8b3b9b8fde',
      'submission_13.csv':'ecadd035ce47f529b11fcf64a8e96d741617e8d397a5e2d62da9e6faf6680616',
      'autoresearch/common/official_v20.ipynb':V20}
assert all(sha(k)==v for k,v in pins.items())
def donor(n):
    assert n==183
    q=np.array([[float(r[k])for k in('x','y','angle')] for r in csv.DictReader(locate('submission_13.csv').open()) if r['n']==str(n)])
    q[:,:2]-=verts(q).min((0,1))
    q[:,2]=(q[:,2]+np.pi/4)%(np.pi/2)-np.pi/4
    return q
np.set_printoptions(precision=6,suppress=True,linewidth=150)
q=donor(183)
C=W-7e-6
def sat(H,P):
    i,j=np.indices((len(H),len(P)))
    return sat_pairs(H,P,i.ravel(),j.ravel()).reshape(len(H),len(P))



# Chord's exact reference [0,C]^2 with bbox centered
Q=q.copy()
Q[:,:2]+=C/2-.5*(verts(q).reshape(-1,2).max(0)+verts(q).reshape(-1,2).min(0))



live=[7,8,9,10,11,111,112,113,114,118,141]
post=np.setdiff1d(np.arange(len(Q)),live)
P=Q[post]


near=post[(Q[post,0]<6.7)&(Q[post,1]<8.5)]
H=Q[near]
A=[0,Q[8,2],Q[112,2]]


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
   r=np.arange(0.,9.,.015)
   X=np.stack(np.meshgrid(r,r),axis=-1).reshape(-1,2)
   d=cKDTree(Q[:,:2]).query(X)[0]
   X=X[(d>.67)&(np.minimum(X,C-X).min(1)>.25)]
   S=np.array([gage(X,np.full(len(X),t))for t in np.arange(48)*np.pi/96])
   i=np.argsort(S.max(0))[::-1]
   V=[]
   for j in i:
     if V and np.min(np.linalg.norm(X[V]-X[j],axis=1))<.45:continue
     V.append(j)
     if len(V)>20:break
   return np.c_[X[V],S[:,V].argmax(0)*np.pi/96,S[:,V].max(0)]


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


def join(a,b,xB=2.8,xL=2.34,yL=3.39,xU=3.42,tB=None):
 if tB is None:tB=a
 L=np.array([[xL,yL,a]])
 B=np.array([[xB,0.,tB]])
 U=np.array([[xU,0.,b]])
 B[0,1]=seg(B,L)[1][0,0]
 U[0,1]=seg(U,B)[1][0,0]
 return np.vstack([L,B,U])


def register(a,b,xtop,y_top=5.835):
 xl=Q[7,0]+.5*(1+abs(np.sin(a))+abs(np.cos(a)))
 yl=seg(np.array([[xl,0.,a]]),Q[[11]])[1][0,0]
 xlB=Q[117,0]+.5*(1+abs(np.sin(a))+abs(np.cos(a)))
 X=join(a,b,xlB,xl,yl,xtop)
 Y=join(a,b,xlB+.02,xl,yl,xtop)
 xb=xlB+.02*(y_top-X[2,1])/(Y[2,1]-X[2,1])
 Z=join(a,b,xb,xl,yl,xtop)
 return Z


def pin(b):
 xU=Q[118,0]-.5*(1+np.cos(b)+abs(np.sin(b)))
 return register(Q[112,2],b,xU)


def relay(b,t):
   xl,yl,a=pin(b)[0]
   xt=pin(b)[2,0]
   xb=Q[117,0]+.5*(1+np.cos(t)+abs(np.sin(t)))
   return join(a,b,xb,xl,yl,xt,t)

J=3200000
D=100000
def stamps(AN):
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
    x=np.arange(h,14*J,2*h)
    
    y=np.arange(h+0,14*J,2*h)
    I=np.stack(np.meshgrid(x,y),axis=-1).reshape(-1,2)
    I=I[(np.minimum(I,14*J-I).min(1)+h>=rad)]
  else:
    I=(A[:,None,:]+h*np.array([[-1,-1],[1,-1],[-1,1],[1,1]])).reshape(-1,2)
  x=I[:,0]; y=I[:,1]
  keep=np.ones(len(x),bool)
  for _,u,v,a,t in F:
    # Each free unit contains a radius 0.5 disk; account for cell and held uncertainty.
    keep&=(abs(u-x)+h)**2+(abs(v-y)+h)**2>=(J//2+rad-b-2)**2
  I=I[keep]; n_disk=len(I)
  live=(D*(np.minimum(I,14*J-I).min(1)+h)[:,None]>=h1*(c+s))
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



def contain(E,order):
  # exact clique check, not certification if numerical cut budget expires
  n=len(E)
  adj=[int.from_bytes(bytes(z),'little') for z in np.packbits(E,bitorder='little',axis=1)]
  flags=0;nodes=0
  def pick(u,l):
    nonlocal nodes
    nodes+=1
    if nodes>200000:raise ValueError(nodes)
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
  m=pick((1<<n)-1,order)
  return [i for i in range(len(E)) if (m>>i)&1],nodes


def gate(host,order,guard=32100,steps=3):
 F=stamps(host);A=None;log=[]
 for i in range(steps):
    k=64<<i;r=10<<i
    I,L,n=cover(F,guard,k,r,A)
    assert len(I)<2500
    E=edges(I,L,k,r)
    p=np.argsort(-E.sum(1).astype(int),kind='stable')
    e=E[p][:,p]
    if steps==1:
       ids,nodes=contain(e,order)
    else:
       ids,nodes=c5flag(e,order)
    log.append([r,k,n,len(I),nodes,len(ids)])
    if not ids:break
    A=I[p[ids]]
 assert not ids,log
 return dict(held=len(host),forbidden=order,guard=guard,log=log)


def roster(G):
 # Contact-vertex list within the physical live seats' neighborhood.
 T=np.vstack([H,G]);Z=np.vstack([P,G])
 menu=[Q[live]]
 theta=[0.,Q[112,2],Q[8,2],Q[11,2],Q[10,2]]
 raw=[]
 for a in theta:
   cn=np.cos(T[:,2]);sn=np.sin(T[:,2])
   R=np.c_[cn,sn];S=np.tile([np.cos(a),np.sin(a)],(len(T),1))
   N=np.vstack([R,S])
   N=np.vstack([N,np.c_[-N[:,1],N[:,0]]])
   N=np.vstack([N,-N])
   g=.5*(1+abs(np.sin(T[:,2]-a))+abs(np.cos(T[:,2]-a)))
   d=np.tile(g,8)+(N*np.tile(T[:,:2],(8,1))).sum(1)
   i,j=np.triu_indices(len(N),1)
   D=N[i,0]*N[j,1]-N[i,1]*N[j,0]
   m=abs(D)>1e-8
   i=i[m];j=j[m];D=D[m]
   x=(d[i]*N[j,1]-d[j]*N[i,1])/D; y=(N[i,0]*d[j]-N[j,0]*d[i])/D
   m=(x>=1)&(x<=5.2)&(y>=2)&(y<=7.5)
   i=i[m];j=j[m]
   V=np.c_[x[m],y[m],np.full(m.sum(),a)]
   m=np.ones(len(V),dtype=bool)
   for k in (i,j):
      dist=V[:,:2]-T[k%len(T),:2]
      m&=(dist**2).sum(1)<=2.0000001
   V=V[m]
   V=V[sat(V,T).min(1)>-5.e-12]
   raw.append(len(V));menu.append(V)
 R=np.vstack(menu)
 R=R[sat(R,Z).min(1)>-5.e-12]
 R=R[np.sort(np.unique(R.round(8),axis=0,return_index=True)[1])]
 # Retain exact held alternatives; prioritize changed seats within a tied count.
 original=(np.abs(R[:,None]-Q[live]).max(2).min(1)<1.e-7)
 O=np.argsort(original,kind='stable')
 R=R[O];original=original[O]
 E=sat(R,R)>-5.e-12
 sel=None;log=[]
 for order in range(9,1,-1):
    chosen,nodes=contain(E,order)
    log.append([order,nodes])
    if chosen:
      sel=chosen
      break
 assert sel is not None
 return R[sel],dict(events=raw,paid_menu=len(R),original=int(original.sum()),
           chosen_original=int(original[sel].sum()),cliques=log)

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

from ..astra63_recoverbound298.verifier import K, I, cs, pt, rat, F
import functools
fram=functools.lru_cache(maxsize=16384)(lambda l,h:cs(I(l,h)))

def exact(path,check_n=False):
    from ..astra63_recoverbound298.verifier import H as half
    rows=[tuple(rat(r[key]) for key in ('x','y','angle')) for r in csv.DictReader(locate(path).open()) if not check_n or r['n']=='183']
    assert all(abs(t[2]).h<pt('.8').h for t in rows)
    if check_n:
       # up to serialization and floating-point normalization, this is the private chart.
       def mid(k):
           return (I(min((q[k]-half(q[2])).l for q in rows))+I(max((q[k]+half(q[2])).h for q in rows)))/2
       cx=mid(0);cy=mid(1)
       err=max(abs(y-rat(str(float(v)))).h for (x0,y0,a),p in zip(rows,Q)
             for y,v in zip((x0-cx+pt('.5')*pt('13.999893'),y0-cy+pt('.5')*pt('13.999893'),a),p))
       assert len(rows)==len(Q)==183 and err<K//10**10
       return err
    wall=min((pt(str(W))/2-half(a)-abs(t-pt(str(W))/2)).l for x,y,a in rows for t in [x,y])
    gap=K; pairs=0; far=0
    for i,(x,y,a) in enumerate(rows):
        c,s=fram(a.l,a.h)
        for u,v,b in rows[:i]:
           pairs+=1
           dx=x-u;dy=y-v
           # max center-coordinate gap > 1.5 implies strict separation on a wall normal.
           if max(abs(dx).l,abs(dy).l)>3*K//2:
              gap=min(gap,8*K//100);far+=1;continue
           e,f=fram(b.l,b.h)
           g=(1+abs(c*e+s*f)+abs(c*f-s*e))/2
           P=[abs(dx*c+dy*s),abs(dx*s-dy*c),abs(dx*e+dy*f),abs(dx*f-dy*e)]
           gap=min(gap,max(v.l for v in P)-g.h)
    assert min(gap,wall)>0 and pairs==len(rows)*(len(rows)-1)//2
    return dict(pairs=pairs,far=far,gap=gap,wall=wall,scale=K)


def check(tag,Y):
 out=root/tag
 rec=audit(out,Y)
 rec['verified']=exact(out/rec['v20']['file'])
 return rec
def go():
 import resource
 assert abs(np.ptp(verts(Q).reshape(-1,2),axis=0).max()-L)<1.e-10
 d=dict(gate=W,box=C,pins=pins,source=check('source',Q),released=live,nominal_error=exact('submission_13.csv',True),
        roster_bearings=[0.,Q[112,2],Q[8,2],Q[11,2],Q[10,2]],arms={})
 spots=coarse()
 spots=spots[(spots[:,0]<5)&(spots[:,1]>2)&(spots[:,1]<8)][:2]
 assert np.allclose(gage(spots[:,:2],spots[:,2],neighbors=len(Q)),spots[:,3]) and np.allclose(spots[:,:2],[[2.34,3.39],[3.42,5.835]])
 d['gauges']=spots.tolist()
 lower=pin(A[1])[0]
 d['only_L']=gate(np.vstack([P,lower]),10)
 print('lower registration only',d['only_L'])
 for name,b in [('held',None),('cross',A[1]),('same',A[2])]:
    menu=[('',Q[[8,111,112]])] if b is None else [('_secant',pin(b)),('_axis',relay(b,0.)),('_south',relay(b,A[1]))]
    for suffix,G in menu:
       tag=name+suffix
       R,stat=roster(G)
       assert len(R)==(8 if b is None else 4 if suffix=='_secant' else 5)
       M=np.vstack((P,G,R))
       gt=sat(G,G)
       if b is not None:
         assert np.allclose(G[0],lower) and max(abs(gt[0,1]),abs(gt[1,2]))<1.e-10
         D=sat(G,Q)
         assert max(abs(D[0,7]),abs(D[0,11]))<1.e-10
         assert abs(Q[118,0]-G[2,0]-.5*(1+np.cos(b)+abs(np.sin(b))))<1.e-10
         assert name!='cross' or abs(D[2,118])<1.e-10
         stat['phase118_gap']=float(D[2,118])
         assert suffix!='_secant' or abs(G[2,1]-5.835)<1.e-10
         assert suffix=='_secant' or min(abs(D[1,j]) for j in (117,182))<1.e-10
       stat.update(poses=G.tolist(),returns=R.tolist(),edges=[[int(j) for j in np.flatnonzero(row< -1.e-8)] for row in sat(np.vstack((G,R)),Q)],
                   debts=int(184-len(M)),audit=check(tag,M))
       print(tag,len(M),stat['paid_menu'],stat['chosen_original'],stat['audit']['v20']['side'])
       d['arms'][tag]=stat
 p=root/'receipt.json'
 p.write_text(json.dumps(d,sort_keys=True,separators=(',',':'),allow_nan=False)+'\n')
 print(sha(p),'CPU',process_time()-tick,'peak RSS KiB',resource.getrusage(0).ru_maxrss)
if __name__=='__main__':go()

