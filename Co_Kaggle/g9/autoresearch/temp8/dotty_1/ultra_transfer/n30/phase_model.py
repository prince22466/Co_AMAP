"""Continuous-center MIP with geometrically constrained slot/angle choices, n=k²+r axis-saturated case."""
import argparse, itertools as it, math, time, json
from pathlib import Path
import numpy as np
from scipy.optimize import milp,Bounds,LinearConstraint
from scipy.sparse import coo_array
from ..score import polish
from ..experiment import routes

def build(n,L,degrees,timeout,margin=3e-6,phase_cuts=True,fraction=None,maximize=False,keep=()):
 k=math.floor(L);delta=L-k;r=n-k*k
 if len(degrees)>1 and any(x==0 for x in degrees): raise ValueError('only nonzero bearings')
 sites=[];lo=[];hi=[];ig=[];R=[];LB=[];UB=[]
 def var(l,h,b=False):i=len(lo);lo.append(l);hi.append(h);ig.append(int(b));return i
 def row(d,l=-np.inf,h=np.inf):R.append(d);LB.append(l);UB.append(h)
 def add(d,i,v):d[i]=d.get(i,0)+v
 def pair_bounds(d,B):return sum(v*(B[q%2][v<0]) for q,v in d.items())
 for ix,iy in it.product(range(k),repeat=2):
  b=tuple((a+.5+margin,a+.5+delta-margin) for a in (ix,iy));ids=[var(l,h) for l,h in b]
  sites.append((ix,iy,ids,b,[(0.,None,b)],True))
  # Pairwise axis ordering. Positions at the phase's crossing within each row/column.
  if ix:row({ids[0]:1,sites[(ix-1)*k+iy][2][0]:-1},l=1+margin)
  if iy:row({ids[1]:1,sites[ix*k+iy-1][2][1]:-1},l=1+margin)
 for ix,iy in it.product(range(-1,k),repeat=2):
  if phase_cuts and ix in (-1,k-1) and iy in (-1,k-1): continue  # corner obstruction
  cand=[]
  for t_deg in degrees:
   t=math.radians(t_deg);c=abs(math.cos(t));s=abs(math.sin(t));a=(c+s)*.5;p=a-delta*s*c
   # Tile avoids intersecting the mandatory x/y phase bands with chord > residual width.
   B=tuple((max(a+margin,i+1+p),min(L-a-margin,i+1+delta-p)) for i in (ix,iy))
   if any(x[0]>x[1] for x in B):continue
   if fraction is not None:
    B=tuple((x,x) for x in [(1-fraction)*z[0]+fraction*z[1] for z in B])
   cand.append((t,B))
  if not cand:continue
  b=tuple((min(B[j][0] for _,B in cand),max(B[j][1] for _,B in cand)) for j in (0,1))
  ids=[var(l,h) for l,h in b]; cs=[]
  for t,B in cand:
   u=var(0,1,1);cs.append((t,u,B))
   for j in [0,1]:
    if B[j][0]>b[j][0]+1e-12:row({ids[j]:1,u:b[j][0]-B[j][0]},l=b[j][0])
    if B[j][1]<b[j][1]-1e-12:row({ids[j]:1,u:b[j][1]-B[j][1]},h=b[j][1])
  row({u:1 for _,u,_ in cs},h=1)
  sites.append((ix,iy,ids,b,cs,False))
 act={u:1 for ix,iy,_,_,opts,ax in sites if not ax for _,u,_ in opts}
 if keep:
  for i,j in keep:
   row({u:1 for ix,iy,_,_,opts,ax in sites if not ax and (i,j)==(ix,iy) for _,u,_ in opts},l=1)
 row(act,l=0 if maximize else r,h=r)
 nHall=0
 if phase_cuts:
  for dimension in (0,1):
   for mask in range(1,1<<k):
    cap=delta*mask.bit_count()
    eligible=[]
    for site in sites:
     if site[5]:continue
     j=site[dimension];inc=sum(1<<j0 for j0 in (j,j+1) if 0<=j0<k)
     if inc&mask==inc:
      eligible.extend((t,u,2/(1+abs(math.cos(t))+abs(math.sin(t)))) for t,u,_ in site[4])
    if not eligible:continue
    D={u:w for _,u,w in eligible}
    row(D,h=cap);nHall+=1
    # Valid cardinality cover strengthened for the finite minimum weight.
    mx=math.floor((cap+1e-12)/min(D.values()))
    if mx<r:
     row({u:1 for u in D},h=mx);nHall+=1
 signed=set(round(t,12) for t in degrees)
 if not keep and all(t in signed or abs(t-45)<1e-8 for t in set(-x for x in degrees)):
  for d in (0,1):row({u:site[d]+1-(k/2) for site in sites if not site[5] for _,u,_ in site[4]},l=0)
 def branches(t,v):
  seen=set()
  for a in [t,t+math.pi/2,v,v+math.pi/2]:
   for sig in (-1,1):
    q=sig*math.cos(a),sig*math.sin(a);key=tuple(round(z,10) for z in q)
    if key not in seen:seen.add(key);yield q
 def interval(v,B0,B1):
  a=sum(q*(B0[i][0] if q>=0 else B0[i][1]) for i,q in enumerate(v))-sum(q*(B1[i][1] if q>=0 else B1[i][0]) for i,q in enumerate(v))
  b=sum(q*(B0[i][1] if q>=0 else B0[i][0]) for i,q in enumerate(v))-sum(q*(B1[i][0] if q>=0 else B1[i][1]) for i,q in enumerate(v))
  return a,b
 def clause(expect,t0,A,ids0,t1,B,ids1,allA,allB):
  h=.5*(1+abs(math.cos(t0-t1))+abs(math.sin(t0-t1)))+margin
  possible=[]
  for q in branches(t0,t1):
   l,u=interval(q,A,B)
   if l>=h+1e-11:return
   if u>=h-1e-11:possible.append(q)
  if not possible:
   row(expect,h=len(expect)-1);return
  neg=len(expect)
  if len(possible)==1:
   q=possible[0];lb,_=interval(q,allA,allB);dr={ids0[0]:q[0],ids0[1]:q[1],ids1[0]:-q[0],ids1[1]:-q[1]}
   for ix in expect:add(dr,ix,-(h-lb))
   row(dr,l=h-neg*(h-lb));return
  select={q:-1 for q in expect}
  for q in possible:
   x=var(0,1,1);select[x]=1
   lb,_=interval(q,allA,allB)
   row({ids0[0]:q[0],ids0[1]:q[1],ids1[0]:-q[0],ids1[1]:-q[1],x:lb-h},l=lb)
  row(select,l=1-neg)
 for i,a in enumerate(sites):
  for b in sites[:i]:
   if a[5] and b[5] and (a[0]==b[0] or a[1]==b[1]):continue
   sqdist=sum(max(x[0]-y[1],y[0]-x[1],0)**2 for x,y in zip(a[3],b[3]))
   if sqdist>(2+4*margin):continue
   for (t,u,B),(v,w,C) in it.product(a[4],b[4]):
    clause({x:1 for x in (u,w) if x is not None},t,B,a[2],v,C,b[2],a[3],b[3])
 ir=[];ic=[];dat=[]
 for i,d in enumerate(R):
  for j,v in d.items():
   if abs(v)>1e-17:ir.append(i);ic.append(j);dat.append(v)
 A=coo_array((dat,(np.asarray(ir,dtype=np.int32),np.asarray(ic,dtype=np.int32))),shape=(len(R),len(lo))).tocsc()
 start=time.monotonic()
 obj=np.zeros(len(lo));
 if maximize:obj[list(act)]=-1
 ans=milp(obj,integrality=np.asarray(ig),bounds=Bounds(lo,hi),constraints=LinearConstraint(A,np.asarray(LB),np.asarray(UB)),
          options={'time_limit':timeout,'mip_rel_gap':0})
 record={'n':n,'L':L,'phase_cuts':phase_cuts,'fraction':fraction,'keep_rotated_slots':keep,'maximize':maximize,'solver_objective':float(ans.fun) if ans.fun is not None else None,'solver_objective_dual_bound':float(ans.mip_dual_bound) if getattr(ans,'mip_dual_bound',None) is not None else None,'hall_constraints':nHall,'basis_angles_deg':degrees,'axis_count':k*k,'extra_rotated_tiles':r,'rotated_cells':len(sites)-k*k,'rotated_cell_angle_options':len(act),'boundary_cells':sum((a in (-1,k-1) or b in (-1,k-1)) for a,b,_,_,_,ax in sites if not ax),'binaries':sum(ig),'rows':len(R),'solver_status':int(ans.status),'message':ans.message,'duration_s':time.monotonic()-start,'time_limit_s':timeout,'margin':margin}
 if ans.x is not None:
  pts=[(ans.x[xy[0]],ans.x[xy[1]],t) for a,b,xy,_,opts,ax in sites for t,u,C in opts if u is None or ans.x[u]>.5]
  record['witness_n']=len(pts)
  if len(pts)==n or maximize:
   p=np.array(pts); l,rows=polish(p); record.update(LP_side=l,LP_routes=routes(rows) if rows else None,witness=rows,raw_routes=routes([tuple(repr(float(x)) for x in z) for z in p]))
 return record
def main():
 p=argparse.ArgumentParser();p.add_argument('n',type=int);p.add_argument('L',type=float);p.add_argument('angles');p.add_argument('timeout',type=float);p.add_argument('output',type=Path);p.add_argument('--no-phase-cuts',action='store_true');p.add_argument('--fraction',type=float);p.add_argument('--maximize',action='store_true');p.add_argument('--keep',default='');a=p.parse_args()
 res=build(a.n,a.L,[float(x) for x in a.angles.split(',')],a.timeout,phase_cuts=not a.no_phase_cuts,fraction=a.fraction,maximize=a.maximize,keep=[tuple(map(int,t.split(':'))) for t in a.keep.split(',') if t]);a.output.write_text(json.dumps(res,indent=2));print({k:v for k,v in res.items() if k!='witness'},flush=True)
if __name__=='__main__':main()
