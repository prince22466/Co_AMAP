"""197: split diagonal bypass. Local hard counts only, no submission."""
import os
for name in ['OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS','OMP_NUM_THREADS']:os.environ[name]='1'
from time import process_time
tick=process_time()
import numpy as np,csv,json,hashlib
from pathlib import Path
from ..ultra_318.strike import verts,sat_pairs,V20
from ..ultra_58_phasehub.core import audit_control

W=14.53053390593275
L=14.707106781186561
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
    assert n==201
    q=np.array([[float(r[k])for k in('x','y','angle')] for r in csv.DictReader(open(locate('submission_13.csv'))) if r['n']==str(n)])
    q[:,:2]-=verts(q).min((0,1))
    assert np.count_nonzero(q[:,2])==18
    return q
np.set_printoptions(precision=6,suppress=True,linewidth=150)
q=donor(201)
C=W-7e-6
def sat(H,P):
    i,j=np.indices((len(H),len(P)))
    return sat_pairs(H,P,i.ravel(),j.ravel()).reshape(len(H),len(P))

Q=q.copy()

t=C-14
def assemble(N=14,d=1,t=t):
    A=np.array([[i+.5,j+t+.5,0] for i in range(N) for j in range(i+1+d,N)])
    B=A[:,[1,0,2]]
    return np.vstack((A,B))
P=assemble()

def wing(a,k=1,hand=1,b=t):
  # top wing braced at outer x,y limit of bay
  c=np.cos(a);s=np.sin(a);h=.5*(abs(s)+abs(c))
  return np.array([k-1+h,k+1+b-h,hand*a])
def twin(a,k=1,hand=1,b=t):
  x=wing(a,k,hand,b)
  return [x,x[[1,0,2]]*[1,1,-1]]
def center(a,k=1,dp=0,dm=0):
  return np.array([k+.5+t/2+dp-dm,k+.5+t/2+dp+dm,a])
def full(a=0,b=0,alt=1):
 return np.vstack([np.vstack([twin(a,i,hand=alt**i) for i in range(1,14)]),[center(b*alt**i,i) for i in range(14)]])

a=.20; b=.25
def host(alt=1):
 X=full(a,b,alt)
 # centers k5..8 rows31..34, wings k6..8 rows10..15
 mask=np.ones(len(X),bool)
 mask[10:16]=0
 mask[31:35]=0
 return np.vstack((P,X[mask])),X[~mask]
H,R=host()

def joint(s=.0):
    return np.vstack([center(np.pi/4,6.5,e*s,e/(8**.5)) for e in [-1,1]])
B=joint(.009)
Y=np.vstack((H,B))

J=3200000
WALL=J*14531//1000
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
    x=np.arange(h,WALL,2*h)

    y=np.arange(h+0,WALL,2*h)
    I=np.stack(np.meshgrid(x,y),axis=-1).reshape(-1,2)
    I=I[(np.minimum(I,WALL-I).min(1)+h>=rad)]
  else:
    I=(A[:,None,:]+h*np.array([[-1,-1],[1,-1],[-1,1],[1,1]])).reshape(-1,2)
  x=I[:,0]; y=I[:,1]
  keep=np.ones(len(x),bool)
  for _,u,v,a,t in F:
    # Each free unit contains a radius 0.5 disk; account for cell and held uncertainty.
    keep&=(abs(u-x)+h)**2+(abs(v-y)+h)**2>=(J//2+rad-b-2)**2
  I=I[keep]; n_disk=len(I)
  live=(D*(np.minimum(I,WALL-I).min(1)+h)[:,None]>=h1*(c+s))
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

def flag(E,order=5):
  # keep every cell in at least one potential clique of requested size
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

def gate(host,order,guard=32100,steps=4):
 F=stamps(host);A=None;log=[]
 for i in range(steps):
    k=64<<i;r=10<<i
    I,L,n=cover(F,guard,k,r,A)
    assert len(I)<2500
    E=edges(I,L,k,r)
    assert min(abs(I.sum(1)-WALL))>J//r
    U=I.sum(1)<WALL
    E&=(U[:,None]==U)
    p=np.argsort(-E.sum(1).astype(int),kind='stable')
    e=E[p][:,p]
    ids,nodes=flag(e,order)
    log.append([r,k,n,len(I),nodes,len(ids)])
    if not ids:break
    A=I[p[ids]]
 assert not ids,log
 return dict(held=len(host),forbidden=order,guard=guard,log=log)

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

def exact(path,check_n=False,W=W):
    from ..astra63_recoverbound298.verifier import H as half
    rows=[tuple(rat(r[key]) for key in ('x','y','angle')) for r in csv.DictReader(open(path)) if not check_n or r['n']=='201']
    assert all(abs(t[2]).h<pt('.8').h for t in rows)
    if check_n:
       # up to serialization and floating-point normalization, this is the donor chart.
       def mid(k):
           return (I(min((q[k]-half(q[2])).l for q in rows))+I(max((q[k]+half(q[2])).h for q in rows)))/2
       cx=mid(0);cy=mid(1)
       err=max(abs(y-rat(str(float(v)))).h for (x0,y0,a),p in zip(rows,Q)
             for y,v in zip((x0-cx+pt('.5')*pt('14.707106781186561'),y0-cy+pt('.5')*pt('14.707106781186561'),a),p))
       assert len(rows)==len(Q)==201 and err<K//10**10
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

def check(tag,Y,w=W,c=C):
 out=root/tag
 rec=audit(out,Y,w,c)
 rec['verified']=exact(out/rec['v20']['file'],W=w)
 return rec

import resource
def run():
  A=np.where((q[:,2]==0)&(abs(q[:,0]-q[:,1])>2))[0]
  q2=q[A].copy()
  q2[np.arange(len(A)),q2[:,:2].argmax(1)]-=L-C
  donor_error=float(np.max(np.min(np.max(abs(P[:,None,:]-q2[None,:,:]),axis=2),axis=1)))
  assert len(A)==len(P)==156 and donor_error<1.e-10
  D0=np.flatnonzero(q[:,2]!=0)
  assert np.max(abs(q[D0,0]-q[D0,1]))<1.e-10
  assert abs(np.diff(q[D0,0])-2**-.5).max()<1.e-10
  # Four losses would be affordable. No 14-diamond subsequence of the
  # original compressed line is being claimed.
  data=dict(pins=pins,source=check('source',Q,L+7e-6,L),source_error=exact(locate('submission_13.csv'),True),
        outer_bank_error=donor_error,outer_bank_labels=A.tolist(),diamond_labels=D0.tolist(),
        narrow_box=W,nominal_box=C)
  data['strict']=check('strict',np.vstack((P,full(0,np.pi/4))))
  data['freeze']=check('freeze',np.vstack((H,R)))
  # Opposed transverse join: one non-integral slide, not a 3 x 2 rectangle.
  U=np.vstack([B+[e/np.sqrt(2),e/np.sqrt(2),0] for e in [-1,0,1]])
  # Both diagonal end stops move outward from the x+y=C section. Contact check all six against both stops.
  X=np.array([[5.69,5.69,0],[C-5.69,C-5.69,0]])
  assert len(H)==186 and len(R)==10
  data['bridge']=check('bridge',np.vstack((H,U,X)))
  data['released_poses']=R.tolist()
  data['recut_poses']=np.vstack((U,X)).tolist()
  data['bridge_fixed_clearance']=float(sat(U,H).min())
  data['end_clearance']=float(sat(X,np.vstack((H,U))).min())
  data['debits']=[np.flatnonzero(z<-1.e-10).tolist() for z in sat(U,R)]
  assert set(sum(data['debits'],[]))==set(range(10))
  data['cap']=gate(Y,4)
  assert data['strict']['n']==data['freeze']['n']==196 and data['bridge']['n']==len(Y)+2*3==194
  p=root/'receipt.json'
  p.write_text(json.dumps(data,sort_keys=True,separators=(',',':'),allow_nan=False)+'\n')
  for key in ['source','strict','freeze','bridge']:
    r=data[key]
    print(key,r['n'],r['upright'],r['verified'],r['v20']['file'],r['v20']['side'])
  print(data['cap'],data['debits'],data['end_clearance'])
  print(sha(p),'CPU',process_time()-tick,'peak RSS KiB',resource.getrusage(0).ru_maxrss)
if __name__=='__main__':run()

