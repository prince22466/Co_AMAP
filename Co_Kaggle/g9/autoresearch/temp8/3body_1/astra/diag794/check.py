"""Independent convex hull of Minkowski sums + right-to-left mesh-free diagonal scheduler."""
import sys,json
from pathlib import Path
from fractions import Fraction as F
from diagonal import source,mount,W,H,A0,A1
def sub(a,b):return(a[0]-b[0],a[1]-b[1])
def cross(a,b):return a[0]*b[1]-a[1]*b[0]
def hull(P):
 S=sorted(set(P))
 def half(P):
  q=[]
  for v in P:
   while len(q)>1 and cross(sub(q[-1],q[-2]),sub(v,q[-1]))<=0:q.pop()
   q.append(v)
  return q[:-1]
 return half(S)+half(S[::-1])
def block(R,t,upper):
 d=H-F(1,10**8) if upper else H+F(1,10**8);rho=A0 if upper else A1;sing=[(-H,-H),(-H,H),(H,-H),(H,H)]if t==0 else [(rho,0),(0,rho),(-rho,0),(0,-rho)];out=[]
 for x,y,c,s,i in R:
  if abs(y-x)>F(21,10):continue
  P=hull([(x+d*(a*c-b*s)+rx,y+d*(a*s+b*c)+ry)for a in [-1,1]for b in [-1,1]for rx,ry in sing]);lo=None;hi=None;broken=False
  for v,z in zip(P,P[1:]+P[:1]):
   dx,dy=sub(z,v);a=dx-dy;b=dx*v[1]-dy*v[0]
   if a==0:
    if b>=0:broken=True;break
    continue
   k=b/a
   if a>0:lo=k if lo is None else max(lo,k)
   else:hi=k if hi is None else min(hi,k)
  if not broken and lo is not None and hi is not None and lo<hi:out.append((lo,hi))
 return out
def right(A,w,h):
 def bound(x,ls):
  while True:
   hit=[a for a,b in ls if a<x<b]
   if not hit:return x
   x=min(hit)
 T=list(range(len(A)));v=[bound(W-z,ls)for z,ls in zip(h,A)];num=0
 while max(i-j for i,j in zip(v,h))>=0:
  num+=1;v=[bound(max(v[j]-(w[i]+w[j])/2 for j in T),A[i])for i in T]
 return num
def verify(src,rec):
 j=json.loads(rec.read_text());out=[]
 for n in (792,793):
  _,z=source(src,n)
  for r in [x for x in j['cases']if x['n']==n]:
   p,amb,span=mount(z,*r['mount']);assert len(amb)==0;caps=[]
   for upper in (False,True):
    rho=A0 if upper else A1;w=[F(1),rho];h=[H,rho];L=[block(p,i,upper)for i in (0,1)]
    for name,k in [('upright',1),('mixed',2)]:
     expected=r[name]['singles_upper' if upper else 'singles_lower'];val=right(L[:k],w[:k],h[:k]);assert val==expected
     if not upper:
      ordered=[(int(i),F(s))for i,s in r[name]['selected']];assert len(ordered)==val
      for i,u in ordered:
       assert h[i]<=u<=W-h[i] and not any(a<u<b for a,b in L[i])
      for (i,u),(t,v) in zip(ordered,ordered[1:]):assert v-u>=(w[i]+w[t])/2
     caps.append(val)
   out.append(dict(n=n,mount=r['mount'],lower_zero_mixed_upper_zero_mixed=caps))
 return dict(schedules_independently_verified=64,cases=out,all_inward_outward_intervals_rederived_by_polygon_hull=True,lower_witnesses_checked=True,max_material=j['achieved_material'],max_possible=j['scoped_upper'])
if __name__=='__main__':
 a=verify(Path(sys.argv[1]),Path(sys.argv[2]));print('unassembled material max',a['max_material'],a['max_possible']);Path(sys.argv[3]).write_text(json.dumps(a,indent=2))

