"""Finite six-to-ten chamber resource screen: no macro-placement search."""
import csv,math,json,sys,time,itertools
from pathlib import Path
from fractions import Fraction as F
import numpy as np
from scipy.optimize import linprog,milp,Bounds,LinearConstraint
from scipy.sparse import csr_matrix
from autoresearch.common.metric_v20 import evaluate_single_puzzle as metric
Q=10**6;W=22_820_000;G=499
def read(src):
 import hashlib
 if hashlib.sha256(src.read_bytes()).hexdigest()!='ecadd035ce47f529b11fcf64a8e96d741617e8d397a5e2d62da9e6faf6680616':raise ValueError('S13')
 rr={}
 for r in csv.DictReader(open(src)):rr.setdefault(int(r['n']),[]).append(r)
 return rr
def make(src):
 R=read(src);items=[];sides={}
 for x in range(1,34):
  for y in range(1,34):
   if x*Q<=W and y*Q<=W:items.append(dict(k=x*y,w=x*Q,h=y*Q,label=['grid',x,y],mixed=0))
 for n,rs in R.items():
  q=np.array([[float(r[p])for p in ('x','y','angle')]for r in rs]);z=q[:,0]+1j*q[:,1];a=q[:,2]
  for ia,v in enumerate([0.,.04,.12,.27,np.pi/4]):
   proj=z*np.exp(1j*v);ext=.5*(abs(np.cos(a+v))+abs(np.sin(a+v)));w=float(np.max(proj.real+ext)-np.min(proj.real-ext));h=float(np.max(proj.imag+ext)-np.min(proj.imag-ext))
   if ia==0:sides[n]=max(w,h)
   # Define the finite held catalogue to use these outer dimension caps; proof
   # is about those rectangles, not arbitrary crops, free deformation or rotation.
   x=math.ceil((w+.000002)*Q);y=math.ceil((h+.000002)*Q);mix=int(np.any(abs(np.sin(2*(a+v)))>1e-5))
   if x>W or y>W:continue
   for iz,ww,hh in [(0,x,y),(1,y,x)]:items.append(dict(k=n,w=ww,h=hh,label=['donor',n,ia,iz],mixed=mix))
 # Remove orientation duplicates with identical dimensional/value signature only.
 seen={};items=[seen.setdefault((t['w'],t['h'],t['k'],t['mixed']),t) for t in items if (t['w'],t['h'],t['k'],t['mixed'])not in seen]
 # Incumbent comparison: evaluate actual original photos near maximum n, not
 # merely compare approximate box width.
 best=max(set([math.isqrt((W//Q)**2)**2]+[n for n,s in sides.items()if s<=(W/Q)-1e-9]));scores={}
 for n in {best,G}:
  if n in R:
   _,_,s,msg=metric(n,R[n]);assert msg=='ok';scores[n]=s
  else:scores[n]=str(math.ceil(math.sqrt(n)))
 return items,dict(max_known_in_box=best,exact=scores)
def dff(x,K,conj=True):
 if 2*x<=W or not conj:return K*x//W
 return K-(K*(W-x)//W)
def amounts(items,defs):
 rows=[];B=[]
 for typ,*arg in defs:
  if typ=='area':rows.append([t['w']*t['h']for t in items]);B.append(W*W)
  elif typ=='c':rows.append([1]*len(items));B.append(10)
  elif typ=='m':rows.append([-1]*len(items));B.append(-6)
  elif typ=='mix':rows.append([-t['mixed']for t in items]);B.append(-2)
  elif typ=='budget':
   a,b,kk=arg;Z=W*W-G*Q*Q
   def morph(t,m,axis):
    cap=W*m//Q;rem=(cap+1)*Q-W*m;waste=t['w']*t['h']-t['k']*Q*Q;assert waste>=0;den=100*Z;num=kk*Z+10*(10-kk)*waste;return (den*m*t[axis]+(rem-1)*num)//(den*Q)
   rows.append([morph(t,a,'w')*morph(t,b,'h')for t in items]);B.append((a*W//Q)*(b*W//Q))
  elif typ=='boost':
   a,b=arg
   # For any chain of <=10 pieces, each floor may round up by at most eps,
   # where sum of 10 eps is strictly below the gap to the next quantum.
   def boost(x,m):
    cap=W*m//Q;rem=(cap+1)*Q-W*m;return (10*m*x+rem-1)//(10*Q)
   rows.append([boost(t['w'],a)*boost(t['h'],b)for t in items]);B.append((a*W//Q)*(b*W//Q))
  elif typ=='u':
   a,b,cc=arg
   def unit_d(x,m):return (m*W//Q)-(m*(W-x)//Q) if cc and 2*x>W else m*x//Q
   rows.append([unit_d(t['w'],a)*unit_d(t['h'],b)for t in items]);B.append((a*W//Q)*(b*W//Q))
  elif typ=='d':
   X,Y,cc=arg;rows.append([dff(t['w'],X,cc)*dff(t['h'],Y,cc)for t in items]);B.append(X*Y)
  else:raise ValueError(typ)
 return rows,B
def definitions():
 out=[('area',),('c',),('m',),('mix',)]
 kk=[1,2,3,4,5,7,9,11,13,16,19,21,22,23,24,27,29,32,36,43,45,46,47,51,57,65,68,69,75,91,92,114,127]
 for a in kk:
  for b in kk:
   if a==b or (a in [1,2,3,7,22,23,46]and b in [1,2,3,7,22,23,46])or (abs(a-b)<=1):
    for c in [0,1]:out.append(('d',a,b,c))
 for a in [1,2,3,4,5,7,9,10,16,20]:
  for b in [1,2,3,4,5,7,9,10,16,20]:
   if a==b or (a in [1,2,3,4,5] and b in [1,2,3,4,5]):
    for c in [0,1]:out.append(('u',a,b,c))
 for a in [1,2,3,4,5,7,9,10,16,20]:
  for b in [1,2,3,4,5,7,9,10,16,20]:
   if a==b or (a in [1,2,3]and b in [1,2,3]):out.append(('boost',a,b))
 for k in [0,2,5,8]:
  for a,b in [(1,1),(1,2),(2,1),(2,2),(1,3),(3,1),(3,3),(4,4),(5,5),(7,7)]:out.append(('budget',a,b,k))
 return out
def core(items,defs):
 rows,B=amounts(items,defs);A=np.array(rows,dtype=float);b=np.array(B,dtype=float);s=np.abs(b);A/=s[:,None];b/=s;A=csr_matrix(A);v=np.array([t['k']for t in items]);z=linprog(-v,A_ub=A,b_ub=b,bounds=(0,None),method='highs');assert z.success
 # lambda on normalized constraints; round multipliers to rational 1e-8.
 T=10**8;Y=[max(0,round(float(x)*T))for x in -z.ineqlin.marginals];l=[F(p,T*abs(B[i]))for i,p in enumerate(Y)];active=[i for i,p in enumerate(Y)if p];limit=sum(l[i]*B[i]for i in active);res=max([F(0)]+[t['k']-sum(l[i]*rows[i][j]for i in active)for j,t in enumerate(items)]);upper=limit+10*res;receipt=dict(items=len(items),dual_active=[[i,int(Y[i])]for i in active],max_exact_count_upper=str(upper),upper_float=float(upper),upper_floor=math.floor(upper))
 if upper<G:return receipt,[]
 # One bounded integer material-selection solve. No positions or complete
 # chamber registrations. Extra coarse dominance to avoid trivial dominated offers.
 result=milp(-v,integrality=np.ones(len(items)),bounds=Bounds(np.zeros(len(items)),np.full(len(items),10)),constraints=LinearConstraint(A,-np.inf,b),options={'time_limit':30,'mip_rel_gap':0.00001})
 receipt['integer_status']=str(result.message);ls=[]
 if result.x is not None:
  X=np.rint(result.x).astype(int);yy=[int(a)for a in X];ok=all(sum(x*y for x,y in zip(row,yy))<=h for row,h in zip(rows,B));receipt['integer_exact_resources_pass']=ok;pos=int(v@X);receipt['integer_count']=pos
  if ok:ls=[dict(items[j],qty=y)for j,y in enumerate(yy)if y]
 return receipt,ls
if __name__=='__main__':
 items,b=make(Path(sys.argv[1]));defs=definitions();print('baseline',b,'catalog',len(items),'cuts',len(defs),flush=True);Path('catalogue.json').write_text(json.dumps(items));r,ls=core(items,defs);Path('preflight.json').write_text(json.dumps(dict(baseline=b,definitions=defs,resource=r,items=ls),indent=2));print(r,ls,flush=True)
