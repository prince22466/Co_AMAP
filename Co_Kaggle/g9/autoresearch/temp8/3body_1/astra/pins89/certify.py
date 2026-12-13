"""Integer exhaustive coverage of every pose. Units: coordinates microns, directions ppm."""
import csv,math,numpy as np,sys,json
from decimal import Decimal as D
from fractions import Fraction as F
A=10**6;Z=9946000
def need(o,m):
 if not o:raise ValueError(m)
def core(path):
 out=[]
 for r in csv.DictReader(open(path)):
  x,y,a=[F(r[k]) for k in ('x','y','angle')];need(abs(a)<1 and 0<x<10 and 0<y<10,'bounds')
  # Alternating Taylor remainder on |a|<1 is <1/17!, hence <1e-12.
  c=sum((-1)**k*a**(2*k)/math.factorial(2*k) for k in range(9))
  s=sum((-1)**k*a**(2*k+1)/math.factorial(2*k+1) for k in range(9))
  out.append([round(x*A),round(y*A),round(c*A),round(s*A)])
 return out
def pins():
 t=974000;b=740000;P=[t+i*999750 for i in range(9)];need(P[-1]==Z-t,'pin endpoints')
 return [(x,y)for x in P[::8]for y in P[::8]]+[(x,y)for x in P[1:-1]for y in [b,Z-b]]+[(x,y)for y in P[1:-1]for x in [b,Z-b]]
def run(b,move=0):
 p=pins();need(len(p)==32 and len(b)==55,'cardinalities')
 M=64;K=16;i,j,k=np.indices((M,M,K),dtype=np.int64).reshape(3,-1);log=[]
 for depth in range(16):
  # t=tan(theta/2) in [-1/2,1/2] covers a full square-bearing period.
  # At bin midpoint C,S floor the exact rational Pythagorean components.
  d=2*K;v=2*k+1-K;e=d*d+v*v
  need(d<=2**20,'int64 parameter range')
  c=A*(d*d-v*v)//e;s=A*(2*d*v)//e
  x=(2*i+1)*Z//(2*M);y=(2*j+1)*Z//(2*M)
  # Half-angle range in theta <= 1/K; cell-center displacement <=
  # sqrt(2)*(Z/(2M)+1) microns. f is nominal aligned square INSIDE
  # every possible entrant; uses 1/(1+delta)>=1-delta.
  radius=(1415*(Z+2*M)+2000*M-1)//(2000*M)
  f=A//2-(A+2*K-1)//(2*K)-radius-1
  g=A//2-3-move;need(f>0 and g>0,'inscribed proxy')
  h=f*(abs(c)+abs(s)-2)
  keep=(x*A>=h)&((Z-x)*A>=h)&(y*A>=h)&((Z-y)*A>=h)
  # Every normalized component has abs error < 1/A. Projection of any
  # vector in the box has error <20 microns. Outer/inner tests include 22.
  for u,v in p:
   dx=x-u;dy=y-v;keep&=(abs(dx*c+dy*s)+22*A>=f*A)|(abs(dy*c-dx*s)+22*A>=f*A)
  for u,v,C,S in b:
   dx=x-u;dy=y-v
   # Two 2-term normalized dot products. Combined error <9/A; use 12/A.
   dd=(abs(C*c+S*s)+abs(C*s-S*c))//A-12
   keep&=(abs(dx*c+dy*s)+22*A>=f*A+g*dd)|(abs(dy*c-dx*s)+22*A>=f*A+g*dd)|(abs(dx*C+dy*S)+22*A>=g*A+f*dd)|(abs(dy*C-dx*S)+22*A>=g*A+f*dd)
  n0=len(i);i,j,k=i[keep],j[keep],k[keep];log.append([n0,len(i)])
  if not len(i):return log
  need(len(i)<80000,'unclosed validation bound')
  M*=2;K*=2
  i=np.tile(2*i,8)+np.repeat([v for v in range(2) for q in range(2)for z in range(2)],len(i))
  j=np.tile(2*j,8)+np.repeat([q for v in range(2) for q in range(2)for z in range(2)],len(j))
  k=np.tile(2*k,8)+np.repeat([z for v in range(2) for q in range(2)for z in range(2)],len(k))
 raise ValueError('cells at depth limit')
if __name__=='__main__':print(json.dumps(run(core('core.csv'),int(sys.argv[1])if len(sys.argv)>1 else 0)))
