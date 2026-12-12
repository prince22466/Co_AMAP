"""Center-eliminating rational support certificates over a continuous shared angle."""
from fractions import Fraction as F
import argparse,hashlib,itertools as it,math,json
from pathlib import Path
import numpy as np
from scipy.optimize import linprog
from ..ultra_transfer.experiment import routes
from ..insert_configuration import fixed_vertices
from autoresearch.common.geometry import groups
from autoresearch.common.score_official import verify
PIN='ecadd035ce47f529b11fcf64a8e96d741617e8d397a5e2d62da9e6faf6680616'
DEG=4
def poly(*x):
 return tuple(F(v) for v in x)+tuple(F(0) for _ in range(DEG+1-len(x)))
def add(a,b):return tuple(x+y for x,y in zip(a,b))
def sc(k,a):return tuple(F(k)*x for x in a)
def pw(a,b):return tuple(sum(a[i]*b[j-i] for i in range(j+1)) for j in range(DEG+1))
def val(a,t):return sum(x*t**i for i,x in enumerate(a))
Z=poly(0);D=poly(1,0,1);Q=pw(D,D);c=poly(1,0,-1);s=poly(0,2);C=pw(c,D);S=pw(s,D)
def normal(palette,k):
 x=C if palette else Q;y=sc(palette,S)
 for _ in range(k%4):x,y=sc(-1,y),x
 return x,y
def support(d):
 if abs(d)==0:return Q
 if abs(d)==1:return sc(F(1,2),add(Q,add(C,S)))
 return sc(F(1,2),add(Q,add(add(pw(c,c),sc(-1,pw(s,s))),sc(2,pw(c,s)))))
def width_half(palette):return sc(F(1,2),add(C,S) if palette else Q)
def bern(a,l,u):
 # Translate t=l+(u-l)x into Bernstein basis on x∈[0,1].
 d=u-l
 m=[sum(a[k]*math.comb(k,j)*l**(k-j)*d**j for k in range(j,DEG+1)) for j in range(DEG+1)]
 return [sum(F(math.comb(i,j),math.comb(DEG,j))*m[j] for j in range(i+1)) for i in range(DEG+1)]
def packpoly(p):return list(map(str,p))
class System:
 def __init__(self,palette,L):
  self.pal=palette;self.L=F(L);self.n=len(palette);self.r=(self.L-1)/2;self.R=[]
 def row(self,A,b,guard=True,name=''):
  return self.R.append((A,b,guard,name))
 def wall(self,i,lo,hi):
  w=width_half(self.pal[i])
  for d in (0,1):
   self.row({2*i+d:Q},add(sc(hi[d]-self.L/2,Q),sc(-1,w)),name=f'wall+{i}:{d}')
   self.row({2*i+d:sc(-1,Q)},add(sc(self.L/2-lo[d],Q),sc(-1,w)),name=f'wall-{i}:{d}')
 def pair(self,i,j,k,owner,guard=True,align=False):
  dx,dy=normal(self.pal[owner],k)
  U={2*i:dx,2*i+1:dy,2*j:sc(-1,dx),2*j+1:sc(-1,dy)}
  b=Z if align else sc(-1,support(self.pal[i]-self.pal[j]))
  self.row(U,b,guard=guard,name=f'pair:{i}:{j}:{k}:{owner}')
  if align:self.row({q:sc(-1,a)for q,a in U.items()},Z,guard=False,name=f'align:{i}:{j}')
 def matrices(self,t,delta=0):
  a=np.zeros((len(self.R),2*self.n));b=np.zeros(len(self.R))
  d=(1+t*t)**2
  for i,(A,H,guard,_) in enumerate(self.R):
   for j,q in A.items():a[i,j]=float(val(q,t))/d
   b[i]=float(val(H,t))/d-delta*guard
  return a,b
 def oracle(self,t,guard=False):
  F,b=self.matrices(float(t),1e-8 if guard else 0.)
  if not guard:
   F=np.column_stack((F,-np.ones(len(F))));C=np.r_[np.zeros(2*self.n),1.]
   range_=[(-float(self.r),float(self.r))]*(2*self.n)+[(None,None)]
  else:
   C=np.zeros(2*self.n);range_=[(-float(self.r),float(self.r))]*(2*self.n)
  s=linprog(C,A_ub=F,b_ub=b,bounds=range_,method='highs',options={'primal_feasibility_tolerance':1e-9,'dual_feasibility_tolerance':1e-9})
  if not s.success:return None
  if not guard:
   lam=s.ineqlin.marginals
   return float(s.fun),[(i,Fraction_positive(-x))for i,x in enumerate(lam) if x<-1e-10]
  p=s.x.reshape(-1,2)+float(self.L/2)
  a=np.array(self.pal)*2*math.atan(float(t))
  return np.column_stack((p,a))
 def certify(self,lam,l,u):
  p=Z;q={}
  for k,w in lam:
   A,b,_,_=self.R[k]
   p=add(p,sc(w,b))
   for j,c in A.items():q[j]=add(q.get(j,Z),sc(w,c))
  slack=F(0);sgn=0;unk=0
  for a in q.values():
   if a==Z:continue
   b=bern(a,l,u);lo,hi=min(b),max(b)
   if lo>=0:p=add(p,sc(self.r,a));sgn+=1
   elif hi<=0:p=add(p,sc(-self.r,a));sgn+=1
   else:slack+=self.r*max(-lo,hi);unk+=1
  top=max(bern(p,l,u))+slack
  return top,p,slack,len(q),sgn,unk
def Fraction_positive(x):return F(round(x*10**10),10**10)
def evaluate(P):
 rows=[tuple(repr(float(t))for t in s)for s in P];z=routes(rows)
 return dict(rows=rows,route_sides=z,side=max(map(float,z)) if all(z) else None)
def rail_control():
 L=F('6.20');p=[1,1,1,-1,-1,-1,0];G=System(p,L)
 W=F('2.920');H=F('2.725')
 rooms=[((F('.1'),F('.1')),(F('.1')+W,F('.1')+H)),
        ((F('3.12'),F('.1')),(F('3.12')+W,F('.1')+H)),
        ((F('.1'),F('3.05')),(F('1.23'),F('4.19')))]
 for i in range(7):
  lo,hi=rooms[0 if i<3 else 1 if i<6 else 2];G.wall(i,lo,hi)
 for k in (0,3):
  for i in range(k,k+2):
   G.pair(i,i+1,0,i)
   G.pair(i,i+1,1,i,False,True)
 return G,rooms,W,H
def analytical_rail(t,rooms):
 H=F(1)+t*t;c0=(1-t*t)/H;s0=2*t/H;P=[]
 # Exact rational center positions, slightly padded rigid centerline spacing.
 for i,sgn in enumerate([1,-1,0]):
  xy=[(a+b)/2 for a,b in zip(*rooms[i])]
  if sgn==0:P.append([float(xy[0]),float(xy[1]),0.]);continue
  for j in (-1,0,1):
   A=j*(1+F('0.00000010'))
   P.append([float(xy[0]+A*c0),float(xy[1]+A*s0*sgn),sgn*2*math.atan(float(t))])
 return np.asarray(P)
def global_scan(G,left,right,max_nodes,mode='first',width=F(1,10**8)):
 work=[(left,right)];rejected=[];unresolved=[];found=[];n=0
 # Coarse sampled center oracles are not an angle-grid feasibility assumption.
 while work and n<max_nodes:
  l,u=work.pop(0);mid=(l+u)/2;n+=1
  v=G.oracle(mid)
  if v is None:
    unresolved.append([str(l),str(u),'LP failed']);continue
  tau,w=v
  if tau>0:
    val,p,E,r,ns,unk=G.certify(w,l,u)
    if val<0:
      rejected.append(dict(left=str(l),right=str(u),upper=str(val),scalar=packpoly(p),sign_unknown_error=str(E),
            multiplier_support=[[j,str(f)]for j,f in w],coordinate_count=r,sign_stable=ns,sign_unknown=unk))
      continue
  else:
    a=G.oracle(mid,True)
    if a is not None:
      C=evaluate(a)
      if C['side'] is not None and C['side']<float(G.L)+1e-8:
       found.append(dict(t=str(mid),bearing_deg=math.degrees(2*math.atan(float(mid))),**C))
       if mode=='first':break
  if u-l<=width:
   unresolved.append([str(l),str(u),'width cap']);continue
  work.extend([(l,mid),(mid,u)])
 unfinished=unresolved+[[str(l),str(u),'remaining']for l,u in work]
 return dict(processed=n,rejected=rejected,found=found,unresolved=unfinished,min_t_bound=str(left),max_t_bound=str(right))
def ctl():
 G,rooms,W,H=rail_control()
 lo=F('0.37430');hi=F('0.37440')
 # Explicit exact test interval from projections of the line of three units.
 width=add(sc(3,C),S);height=add(sc(3,S),C)
 out=global_scan(G,F(0),F('.41421356'),256)
 assert out['found'],out
 T=F(out['found'][0]['t']);pad=F('0.00000020')
 l=T-F('0.000001');u=T+F('0.000001')
 # LP hit may be near the interval edge. Select an independently guarded analytic interval within it.
 # Use exact Bernstein signs to prove the whole interval, not just its midpoint.
 candidates=[(F('0.3743')+i*F('.000005'),F('0.374301')+i*F('.000005'))for i in range(400)]
 good=None
 for l,u in candidates:
   e0=max(bern(add(add(width,sc(pad,C)),sc(-W,Q)),l,u))
   e1=max(bern(add(add(height,sc(pad,S)),sc(-H,Q)),l,u))
   if max(e0,e1)<0:good=(l,u,e0,e1);break
 assert good is not None
 p=analytical_rail((good[0]+good[1])/2,rooms);V=evaluate(p);assert V['side'] is not None
 # Ordinary coarse-angle pose sweeps miss this deliberately narrow gate.
 coarse=[]
 for a in range(0,46,5):
  c0=F.from_float(math.tan(math.radians(a)/2))
  tau,w=G.oracle(c0);coarse.append([a,tau])
 assert all(q>0 for _,q in coarse)
 return dict(control=out,analytic_interval=dict(lo=str(good[0]),hi=str(good[1]),width_slack_max=str(good[2]),height_slack_max=str(good[3]),polished=V),coarse=coarse)
if __name__=='__main__':
 a=argparse.ArgumentParser();a.add_argument('out',type=Path);z=a.parse_args();d=ctl();z.out.write_text(json.dumps(d,indent=2))
 p=d['control'];print(p['processed'],len(p['rejected']),p['found'][0]['bearing_deg'],p['found'][0]['side'])
