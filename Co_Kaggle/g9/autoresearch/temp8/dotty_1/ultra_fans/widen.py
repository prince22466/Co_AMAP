"""Guarded all-bearing dual for a chamber; exact certificate after choosing the probe weights."""
from fractions import Fraction as F
import argparse, itertools as it, math,json
from pathlib import Path
import numpy as np
from scipy.optimize import linprog
from .capacity import dot,cross,uv,min_chord,cap,polygon
den=10**22
def norm_bounds(v):
 q=dot(v,v);j=math.isqrt(q.numerator*den*den//q.denominator)
 return F(j,den),F(j+1,den)
def cut(poly,n,h):
 out=[]
 for p,q in zip(poly,poly[1:]+poly[:1]):
  a=dot(p,n)-h;b=dot(q,n)-h
  if a<=0:out.append(p)
  if (a<0<b) or (a>0>b):out.append(tuple(v+(w-v)*a/(a-b) for v,w in zip(p,q)))
 return out
def inset_frame(p,steps=24):
 # Enlarge exact feasible center poly via a lower bound on inscribed disk support.
 center=p
 for a,b in zip(p,p[1:]+p[:1]):
  n=(b[1]-a[1],a[0]-b[0]);l,h=norm_bounds(n)
  center=cut(center,n,dot(a,n)-l/2)
  if not center:return []
 # Every point on any square is within circumradius of its center. Exact enclosing frame.
 outer=list(p);R=norm_bounds((F(1,2),F(1,2)))[1]
 for n0 in range(-steps,steps+1):
  c,s=uv(F(n0,steps))
  for n in [(c,s),(-c,-s),(s,-c),(-s,c)]:
   z=max(dot(q,n) for q in center)
   outer=cut(outer,n,z+R)
 return outer

def verify_dual(comb,modes,proposal):
    v=[(i,F(repr(float(z))).limit_denominator(10**9)) for i,z in enumerate(proposal) if z>1e-10]
    minimum=min(sum(w*comb[i][1][j] for i,w in v) for j in range(len(modes)))
    assert minimum>0
    v=[(i,w/minimum) for i,w in v]
    assert all(sum(w*comb[i][1][j] for i,w in v)>=1 for j in range(len(modes)))
    value=sum(w*comb[i][0] for i,w in v)
    return dict(bound=int(value),value=float(value),probes=[dict(weight=str(w),B=str(comb[i][0]),mode_charge=list(map(str,comb[i][1])),normal=list(map(str,comb[i][2])),spacing=str(comb[i][3]),phase=str(comb[i][4])) for i,w in v])
def certificate(p,arcs):
  normals={(F(1),F(0)),(F(0),F(1))}
  for q in map(F,['.085','.17','.25','.33','.414','.5','-.085','-.17','-.25','-.33','-.414','-.5']):
   c,s=uv(q);normals.update([(c,s),(-s,c)])
  def bound(poly,axial_only=False):
   C=[]
   if not poly or len(poly)<3:return dict(bound=0,value=0,probes=[])
   for n,h in it.product(sorted(normals),map(F,['1','.975','.95','.9'])):
    if axial_only and n not in [(1,0),(0,1)]:continue
    B,q=cap(poly,n,h);z=[min_chord(a,n,h) for a in arcs]
    C.append((B,z,n,h,q))
   m=np.asarray([z for B,z,*_ in C],float).T;b=np.asarray([B for B,*_ in C],float)
   fit=linprog(b,A_ub=-m,b_ub=-np.ones(len(arcs)),bounds=(0,None),method='highs')
   assert fit.success
   return verify_dual(C,arcs,fit.x)
  p2=inset_frame(p,12)
  raw=abs(sum(cross(a,b) for a,b in zip(p,p[1:]+p[:1])))/2
  if not p2: ext=F(0)
  else:ext=abs(sum(cross(a,b) for a,b in zip(p2,p2[1:]+p2[:1])))/2
  a=bound(p,True);j=bound(p);f=bound(p2)
  return dict(area_upper=int(raw),trimmed_area_upper=int(ext),axis_dual=a,joint_dual=j,trimmed_joint_dual=f,
     cap=min(int(raw),int(ext),a['bound'],j['bound'],f['bound']))
def main():
 a=argparse.ArgumentParser();a.add_argument('out',type=Path);z=a.parse_args()
 # Entire quarter-turn and continuous, so this is not a finite angle bank.
 ends=[F('-0.415')+i*F('.83')/12 for i in range(13)]
 arcs0=list(zip(ends[:-1],ends[1:]))
 menus=dict(all=arcs0,diagonal=[(F('-.043'),F('.043')),(F('.345'),F('.415')),(F('-.415'),F('-.345'))])
 jobs=[('6.49','6.49'),('6.905','6.075'),('9.44','3.54'),('10.9','2.08'),('11.96','1.02'),('4.01','4.01')];out=[]
 for A,B in jobs:
  for mode,arcs in menus.items():
   r=certificate(polygon(F(A),F(B))[0],arcs)
   if A=='4.01' and mode=='all':assert r['cap']>=6,r
   row=dict(A=A,B=B,mode=mode,data=r,arcs=[[str(a),str(b)] for a,b in arcs]);out.append(row)
   z.out.write_text(json.dumps(out,indent=2))
   print(A,B,mode,r['cap'],r['axis_dual']['bound'],r['joint_dual']['bound'],r['trimmed_joint_dual']['bound'],flush=True)
if __name__=='__main__':main()
