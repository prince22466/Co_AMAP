"""184: dual windows. Local hard counts only, no submission."""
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



WX=np.array([2.586,4.35,0.])
EX=np.array([3.821,4.925,Q[8,2]])


wbox=(2.460001,2.99985,4.35015,4.74985)
ebox=(3.219001,4.7,4.20015,4.99985)
sbox=(1.,5.,2.,3.99985)
nbox=(1.,5.,5.00015,7.5)
axes=[0,Q[8,2],Q[112,2],Q[11,2],Q[10,2],np.pi/4,-Q[8,2],-Q[112,2]]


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


def pairlist():
 w=reg(P,wbox,axes,[WX]);e=reg(P,ebox,axes,[EX])
 indices=np.stack(np.where(sat(w,e)>=-1.e-11),axis=1)
 return w,e,indices
def caps(Z):
  lo=np.array([i for i in live if Q[i,1]<4])
  hi=np.array([i for i in live if Q[i,1]>5])
  return [reg(Z,box,axes,Q[i]) for box,i in [(sbox,lo),(nbox,hi)]]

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
def graph(S,N):
   G=np.vstack((S,N)); M=sat(G,G)>-1.e-11
   return G,M
def evaluate(G,M,idx):
  sel=np.flatnonzero(idx)
  T=M[sel][:,sel]
  return sel[Lmax(T,11)]

def solve(G,M):
    s=G[:,1]<4.
    assert np.all((G[:,1]>5.)|s)
    a=evaluate(G,M,s);b=evaluate(G,M,~s)
    assert max(len(a),len(b))<6
    q=np.r_[a,b].astype(int)
    # The independent maxima attain a joint upper iff this particular union is legal.
    if M[q][:,q].sum()!=len(q)*(len(q)-1):
        q=evaluate(G,M,np.ones(len(G),bool))
    assert M[q][:,q].sum()==len(q)*(len(q)-1)
    return [int(s.sum()),int((~s).sum()),len(a),len(b),len(q)],G[q],G[a],G[b]
def compare(w,e,i,j,Z,M):
    pair=np.vstack((w[i],e[j]))
    k=sat(Z,pair).min(1)>-1.e-11
    frozen=solve(Z[k],M[k][:,k])
    G2=np.vstack(caps(np.vstack((P,pair))))
    G=unique(np.vstack((Z[k],G2)))
    G=G[sat(G,pair).min(1)>-1.e-11]
    true=solve(G,sat(G,G)>-1.e-11)
    assert frozen[0][-1]<=true[0][-1]
    return pair,frozen,true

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
 w,e,ix=pairlist();Z,M=graph(*caps(P))
 release,sn,sa,nb=solve(Z,M)
 assert len(P)==172 and (len(w),len(e),len(ix))==(46,49,438)
 d=dict(pins=pins,source=check('source',Q),nominal_error=exact('submission_13.csv',True),held=post.tolist(),released=live,
        box=C,target=W,bearings=axes,west=w.tolist(),east=e.tolist(),
        unpinned=dict(result=release,returns=sn.tolist(),audit=check('independent',np.vstack((P,sn)))),
        arms={},matrix=[])
 for pair_index,(i,j) in enumerate(ix.tolist()):
    pair,s,t=compare(w,e,i,j,Z,M)
    d['matrix'].append([i,j]+s[0]+t[0])
    if (i,j) in ((0,0),(3,2),(1,0)):
       tag={(0,0):'parent',(3,2):'stagger',(1,0):'middle'}[(i,j)]
       d['arms'][tag]=dict(ports=pair.tolist(),tax=[[int(k) for k,v in enumerate(row) if v<-1.e-7] for row in sat(pair,Q)])
       if tag=='parent':d['arms'][tag]['ports_only']=check('ports_only',np.vstack((P,pair)))
       for mode,u in [('frozen',s),('linked',t)]:
           R=u[1]; Y=np.vstack((P,pair,R))
           assert int((R[:,1]<4).sum())==u[0][2] and int((R[:,1]>5).sum())==u[0][3]
           d['arms'][tag][mode]=dict(counts=u[0],returns=R.tolist(),audit=check(tag+'_'+mode,Y))
           print(tag,mode,len(Y),u[0],flush=True)
 a=np.array(d['matrix'])
 for k,j in [('frozen',4),('linked',9)]:
    rows,n=np.unique(a[:,j:j+3],axis=0,return_counts=True)
    d[k]=np.c_[rows,n].tolist()
    print(k,d[k],flush=True)
 assert max(a[:,6])==7 and max(a[:,11])==8
 path=root/'receipt.json'
 path.write_text(json.dumps(d,sort_keys=True,separators=(',',':'),allow_nan=False)+'\n')
 print(sha(path),'CPU',process_time()-tick,'peak RSS KiB',resource.getrusage(0).ru_maxrss)
if __name__=='__main__':go()

