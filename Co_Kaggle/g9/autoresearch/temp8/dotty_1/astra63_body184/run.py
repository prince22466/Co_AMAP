"""184: body return. Local hard counts only, no submission."""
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
here=Path(__file__).parent
def locate(k):
    if k.startswith('dotty_1/'): return here.parent/k.removeprefix('dotty_1/')
    if k=='submission_13.csv': return Path('submissions')/k
    return Path(k)
def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()
pins={'dotty_1/astra63_recoverbound298/verifier.py':'240edc7168aacb4705d88a492b9ff98f24a61375ad6426e11005fe8b3b9b8fde',
      'submission_13.csv':'ecadd035ce47f529b11fcf64a8e96d741617e8d397a5e2d62da9e6faf6680616',
      'autoresearch/common/official_v20.ipynb':V20}
assert all(sha(locate(k))==v for k,v in pins.items())
def donor(n):
    assert n==183
    q=np.array([[float(r[k])for k in('x','y','angle')] for r in csv.DictReader(open(locate('submission_13.csv'))) if r['n']==str(n)])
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



axes=[0,Q[8,2],Q[112,2],Q[11,2],Q[10,2],np.pi/4,-Q[8,2],-Q[112,2]]

f=np.array([[Q[117,0]+1,4.6,0.],[Q[117,0]+2,4.6,0.]])
def toll(Z,host=P,ids=post,eps=1.e-10):
 return [tuple(map(int,ids[np.flatnonzero(row<-eps)]))for row in sat(Z,host)]


def vertices(T,a,r):
   x0,x1,y0,y1=r
   cn=np.cos(T[:,2]);sn=np.sin(T[:,2])
   R=np.c_[cn,sn];S=np.tile([np.cos(a),np.sin(a)],(len(T),1))
   N=np.vstack([R,S])
   N=np.vstack([N,np.c_[-N[:,1],N[:,0]]])
   N=np.vstack([N,-N])
   g=.5*(1+abs(np.sin(T[:,2]-a))+abs(np.cos(T[:,2]-a)))
   d=np.tile(g,8)+(N*np.tile(T[:,:2],(8,1))).sum(1)
   N=np.vstack((N,np.eye(2),np.eye(2)))
   d=np.r_[d,x0,y0,x1,y1]
   i,j=np.triu_indices(len(N),1)
   D=N[i,0]*N[j,1]-N[i,1]*N[j,0]
   m=abs(D)>1e-8
   i=i[m];j=j[m];D=D[m]
   x=(d[i]*N[j,1]-d[j]*N[i,1])/D; y=(N[i,0]*d[j]-N[j,0]*d[i])/D
   m=(x>=x0-1e-10)&(x<=x1+1e-10)&(y>=y0-1e-10)&(y<=y1+1e-10)
   i=i[m];j=j[m]
   V=np.c_[x[m],y[m],np.full(m.sum(),a)]
   m=np.ones(len(V),dtype=bool)
   for k in (i,j):
      dist=V[:,:2]-T[k%len(T),:2]
      m&=((dist**2).sum(1)<=2.0000001)|(k>=len(N)-4)
   V=V[m]
   return V[sat(V,T).min(1)>-5.e-12]
def unique(V):return V[np.sort(np.unique(V.round(8),axis=0,return_index=True)[1])]
def reg(T,r,angles,extra=None):
 x0,x1,y0,y1=r
 L=T[(T[:,0]>x0-1.42)&(T[:,0]<x1+1.42)&(T[:,1]>y0-1.42)&(T[:,1]<y1+1.42)]
 V=np.vstack([vertices(L,a,r)for a in angles])
 if extra is not None:V=np.vstack((extra,V))
 V=unique(V)
 return V[sat(V,T).min(1)>-5.e-12]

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


def Lmax(E,limit=6):
  # Search larger orders first, deterministic greedy-color proof for missed order.
  for t in range(limit,1,-1):
     p,n=contain(E,t)
     if p:return p
  if len(E):return [0]
  return []


SBOX=(1.5,3.825,2.50,3.99985)
NBOX=(1.5,4.50,5.00015,6.99)
def side(box,drop=(),R=None,formula=False):
 ids=np.setdiff1d(post,drop)
 if R is None:R=f
 T=np.vstack([Q[ids],R])
 lo=[i for i in live if box[0]<=Q[i,0]<=box[1] and box[2]<=Q[i,1]<=box[3]]
 V=reg(T,box,axes,Q[lo])
 if len(V)==0:return V,[],[]
 # Do not count as a new entrant any stale donor position.
 if drop:
    idx=(np.abs(V[:,None,:2]-Q[list(drop),:2]).max(2)>.10).all(1)
    V=V[idx]
 E=sat(V,V)>-1.e-11
 p=Lmax(E,7)
 return V,p,toll(V[p])
def shortlist(box):
 x0,x1,y0,y1=box
 return [int(i)for i in post if x0-1.42<Q[i,0]<x1+1.42 and y0-1.42<Q[i,1]<y1+1.42]


def frame(D):
 G=[]
 for box,d in zip([SBOX,NBOX],[(12,),D]):
    V,p,t=side(box,d)
    assert len(p)==5
    G.append(V[p])
 d=np.array([12,*D])
 labels=np.setdiff1d(post,d)
 K=np.vstack((Q[labels],f,*G))
 assert np.min(sat(K,K)+np.eye(len(K))*3)>-1.e-10
 return K,labels,np.vstack((f,*G))


aux=(115,182)
v=np.array([-np.sin(Q[8,2]),np.cos(Q[8,2]),0])
g0=frame(aux)[2]
new=np.array([g0[5,0],g0[5,1]+1,0.])
chain=[181,176,177]


line=[119,120,98,99,100,101,102,103,104]
def rung(T=.5,d=aux):
 K,I,G=frame(d)
 B=np.vstack([Q[np.setdiff1d(I,chain+line)],G,new,Q[chain]+T*v])
 assert len(B)==173 and np.min(sat(B,B)+np.eye(len(B))*2)>-1.e-10
 return B
def xslots(B,y,a):
   R=B[:,[1,0,2]].copy()
   R[:,2]*=-1
   T=np.array([[y,0.,-a]])
   lo,hi=seg(T,R)
   g=.5*(abs(np.cos(a))+abs(np.sin(a)))
   x=[];x0=g
   for i in range(13):
     z=nexty(lo,hi,np.array([x0]))[0]
     if z>C-g+1e-10:break
     x.append(float(z));x0=z+1
   return x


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
def nexty(lo,hi,Y):
 D=np.broadcast_to(Y,len(lo)).copy().astype(float)
 for _ in range(lo.shape[1]+1):
    M=(D[:,None]>lo+1e-9)&(D[:,None]<hi-1e-9)
    if not M.any():break
    D=np.maximum(D,np.max(np.where(M,hi,-1e9),axis=1))
 return D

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




def coverage(B,loosen):
 assert len(B)==173
 r=20 if loosen else 10
 k=128 if loosen else 64
 R,M,n=cover(stamps(B[:-3] if loosen else B),32100,k,r,None)
 limit=59*J//10 if loosen else 63*J//10
 h=J//(2*r)
 west=R[:,0]<limit
 count=0
 if loosen:
    E=edges(R[west],M[west],k,r)
    p=np.argsort(-E.sum(1).astype(int),kind='stable')
    ids,count=contain(E[p][:,p],5)
    assert not ids
 else:assert not west.any()
 tail=R[~west]
 span_x=int(27*J//2-limit)
 assert tail[:,0].min()-h>=limit
 span_y=int(tail[:,1].max()-tail[:,1].min()+2*h)
 assert 64*(J*J-span_y*span_y)>span_x*span_x
 return dict(pitch=r,bins=k,disk=n,total=len(R),west=int(west.sum()),nodes=count,
     limit=int(limit),xspan=span_x,yspan=span_y,scale=J,cap=182 if loosen else 181)
def study():
 from itertools import combinations
 groups=[]
 for box in (SBOX,NBOX):
    J0=shortlist(box)
    search=[]
    for size in range(3):
      found=[]
      for d in combinations(J0,size):
        V,p,tags=side(box,d)
        if p and len(p)>=5:found.append(d)
        search.append(dict(labels=d,menu=len(V),count=len(p),hits=tags))
      if found:break
    groups.append(dict(available=J0,tests=search,minimum=size,hits=found))
 assert groups[0]['hits']==[(12,)]
 assert groups[1]['hits']==[(88,115),(88,182),(115,182)]
 assert not any(set(g)&set(groups[0]['available']) for g in groups[1]['hits'])
 return groups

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
    rows=[tuple(rat(r[key]) for key in ('x','y','angle')) for r in csv.DictReader(open(path)) if not check_n or r['n']=='183']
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
 d=dict(gate=W,box=C,pins=pins,source=check('source',Q),released=live,nominal_error=exact(locate('submission_13.csv'),True),
        roster_bearings=axes,windows=f.tolist(),south_north=study(),oblique=chain,row=line,cases={})
 A0=[P,f]
 for box in [SBOX,NBOX]:
    Z,ix,t=side(box)
    A0.append(Z[ix])
 d['no_outer_moves']=check('no_outer_moves',np.vstack(A0))
 print('baseline',d['no_outer_moves']['n'],flush=True)
 for D0 in d['south_north'][1]['hits']:
    stem='body_'+'_'.join(map(str,D0))
    Base,labels,G=frame(D0)
    assert set(sum(toll(G),()))=={12,*D0}
    assert toll(new[None,:],Base,np.r_[labels,np.arange(300,312)])==[(181,)]
    Y=rung(d=D0)
    y=Q[119,1];xx=xslots(Y,y,0.)
    assert len(xx)==8
    Z=np.c_[xx,np.full(8,y),np.zeros(8)]
    assert toll(Y[-3:],Q[line],np.array(line))==[(),(),(119,)]
    rowcase=dict(charged=[12,*D0],departures=toll(G),positions=G.tolist(),entered=new.tolist(),
              train=Y[-3:].tolist(),paid=Z.tolist(),
              frozen=check(stem,Base),after=check(stem+'_train',np.vstack([Y,Z])),
              fixed=coverage(Y,False),loose=coverage(Y,True))
    if D0==aux:
       rowcase['remove_only']=check('remove_only',Q[np.setdiff1d(np.arange(len(Q)),[12,*D0])])
       rowcase['omit_181']=check('omit_181',np.vstack([Q[np.setdiff1d(labels,[181])],G,new]))
       rowcase['without_train']=check('without_train',np.vstack([Q[np.setdiff1d(labels,chain+line)],G,Q[chain+line]]))
       assert rowcase['without_train']['n']==rowcase['after']['n']==181
    d['cases'][stem]=rowcase
    print(stem,rowcase['fixed'],rowcase['loose'],flush=True)
 p=root/'receipt.json'
 p.write_text(json.dumps(d,sort_keys=True,separators=(',',':'),allow_nan=False)+'\n')
 print(sha(p),'CPU',process_time()-tick,'peak RSS KiB',resource.getrusage(0).ru_maxrss)
if __name__=='__main__':go()

