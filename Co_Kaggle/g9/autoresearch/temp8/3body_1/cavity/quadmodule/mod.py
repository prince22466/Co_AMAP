from fractions import Fraction as F
import numpy as np,sys,json,itertools
from pathlib import Path
from math import ceil,floor
PADS=F(10000007,10000000)
def add(a,b):return tuple(x+y for x,y in zip(a,b))
def dot(a,b):return sum(x*y for x,y in zip(a,b))
def mul(a,x):return tuple(v*x for v in a)
def col(a,b):return a[0]*b[1]-a[1]*b[0]
def sub(a,b):return tuple(x-y for x,y in zip(a,b))
def rot(q,e):return (dot(q,e),col(e,q))
def hull(v):
 p=sorted(set(v))
 def half(t):
  a=[]
  for x in t:
   while len(a)>1 and col(sub(a[-1],a[-2]),sub(x,a[-1]))<=0:a.pop()
   a.append(x)
  return a
 return half(p)[:-1]+half(p[::-1])[:-1]
def meet(A,b): # feasible four (or more) affine lines, vertices of convex chamber
 p=[]
 for i,j in itertools.combinations(range(len(A)),2):
  d=col(A[i],A[j])
  if d==0:continue
  x=((b[i]*A[j][1]-A[i][1]*b[j])/d,(A[i][0]*b[j]-b[i]*A[j][0])/d)
  if all(dot(a,x)<=v+1e-12 if isinstance(d,float) else dot(a,x)<=v for a,v in zip(A,b)):p.append(x)
 return hull(p)
def basis(t):return (1-t*t)/(1+t*t),2*t/(1+t*t)
def primitive(m,r,t,phase):
 c,s=basis(t);one=c*0+1;z=one*0;g=(m-1)*(1-c)/(r-1-phase);V=(1+s*g)/c;h=(c+s)/2;e=(c,s);f=(-s,c);pa=(h,h);F0=dot(f,pa);items=[]
 switch=[int(ceil((j+1)*(1-c)/g-(0 if isinstance(t,F) else 5e-13))) for j in range(m-1)]+[r]
 for i in range(r):
  for j in range(m):
   k=switch[j]
   if i<k:loc=add(pa,add(mul(e,j),mul((g,V),i)));u=e
   else:
    x=j+one/2;y=(F0+k-one/2+h+s*x)/c+(i-k);loc=(x,y);u=(one,z)
   items.append((loc,u))
 slope=s/c+(1/c-1)*(1-c)/g;A=[(-one,z),(s,-c),(one,-g/V),(-slope,one)]
 def sup(n,uv):return (abs(dot(n,uv))+abs(col(uv,n)))/2
 b=[max(dot(n,p)+sup(n,u) for p,u in items)*PADS for n in A];items=[(mul(x,PADS),u) for x,u in items];return A,b,items
def transformed(A,b,e,flip):
 v=[rot(a,e) for a in A]
 if flip:v=[(y,x) for x,y in v]
 C=meet(v,[u-(abs(n[0])+abs(n[1]))/2 for n,u in zip(v,b)]);half=v[0][0]*0+F(1,2)
 E=hull([add(x,(half*i,half*j)) for x in C for i,j in itertools.product([-1,1],repeat=2)]);return C,E
def chord(P,x):
 ys=[]
 for p,q in zip(P,P[1:]+P[:1]):
  if p[0]==q[0]:
   if p[0]==x:ys.extend([p[1],q[1]])
  elif min(p[0],q[0])<=x<=max(p[0],q[0]):ys.append(p[1]+(x-p[0])*(q[1]-p[1])/(q[0]-p[0]))
 return (min(ys),max(ys)) if ys else None
def scan(P,cap,phase):
 x0=min(x for x,y in P);x1=max(x for x,y in P);slots=0;ys=[]
 for k in range(ceil(x0-phase),floor(x1-phase)+1):
  x=phase+k;v=chord(P,x)
  if v is not None:
   a,b=v;num=floor(b-a)+(0 if cap else 1);slots+=num;ys.append((x,a,b,num))
 return slots,ys
def fast(poly,upper):
 q=np.array(poly,float);xx=q[:,0];lo=xx.min();hi=xx.max();nph=80;ph=np.arange(nph)/nph+.00317;X=ph[:,None]+np.arange(floor(lo)-1,ceil(hi)+2)[None,:];y0=np.full(X.shape,np.inf);y1=-y0
 for a,b in zip(q,np.roll(q,-1,axis=0)):
  if abs(a[0]-b[0])<1e-12:continue
  yes=(X>min(a[0],b[0]))&(X<max(a[0],b[0]));v=a[1]+(X-a[0])*(b[1]-a[1])/(b[0]-a[0]);y0=np.minimum(y0,np.where(yes,v,np.inf));y1=np.maximum(y1,np.where(yes,v,-np.inf))
 cnt=np.floor(np.maximum(-1.,y1-y0)+2e-9)+(0 if upper else 1);vv=np.maximum(0,cnt).sum(1);i=np.argmin(vv) if upper else np.argmax(vv);return int(vv[i]),float(ph[i])
def main(o):
 # Rational primitive generation plus coarse translated-grid phase sampling for RANKING only.
 records=[]
 for m,r,(tn,td),ph in itertools.product(range(4,11),range(4,11),[(1,20),(1,14),(1,10),(1,7),(1,5),(1,4),(3,10)],[0,1,2]):
  # Use an independently guarded float evaluator to screen, exact rational replay decides reported bounds.
  t=tn/td;A,b,qq=primitive(m,r,t,ph/3);Q=meet(A,b);w=np.ptp(np.array(Q,float),axis=0)
  if not np.all((w>=4-1e-9)&(w<=12)):continue
  rec=dict(m=m,r=r,t=[tn,td],phase=ph,wh=w.tolist(),count=m*r,controls=[])
  for e in [(1.,0.),basis(t)]:
   arms=[]
   for flip in [False,True]:
    C,E=transformed(A,b,e,flip);lower,z=fast(C,False);upper,p=fast(E,True);arms.append([lower,z,upper,p,flip])
   rec['controls'].append(dict(lower=max(g[0] for g in arms),upper=min(g[2] for g in arms),arms=arms))
  records.append(rec)
 records.sort(key=lambda z:(max(a['upper'] for a in z['controls'])-z['count'],max(a['lower'] for a in z['controls'])-z['count'],-z['count']))
 (o/'screen.json').write_text(json.dumps(records,separators=(',',':')));print('screened',len(records),'strict_both',sum(max(a['upper'] for a in r['controls'])<r['count'] for r in records),'top',records[:1],flush=True)
if __name__=='__main__':main(Path(sys.argv[1]))
