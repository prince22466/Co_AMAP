"""Finite two-bearing MIP with unrestricted center offsets, from the saturated axis-stabbing count."""
import argparse, itertools, math, time, json
from pathlib import Path
import numpy as np
from scipy.optimize import milp,Bounds,LinearConstraint
from scipy.sparse import coo_array
from .score import polish
from .experiment import routes
def run(n,L,timeout,margin=3e-6):
 k=math.floor(L);require=n-k*k;s=(1+L-k)/2;rc=1-2**-.5
 loc=[]; bounds=[]; kind=[]; nail=[]
 for i,j in itertools.product(range(k),repeat=2):
  x,y=s+i,s+j
  loc.append((x,y));kind.append(0);nail.append((i,j))
  bounds.append(tuple((max(.5+margin,z-.5),min(L-.5-margin,z+.5)) for z in [x,y]))
 for i,j in itertools.product(range(-1,k),repeat=2):
  x,y=s+i+.5,s+j+.5
  bx=tuple((max(2**-.5+margin,z-rc),min(L-2**-.5-margin,z+rc)) for z in [x,y])
  if any(l>h for l,h in bx):continue
  if sum(max(0,l-z,z-h) for (l,h),z in zip(bx,(x,y)))>rc+1e-12:continue
  loc.append((x,y));kind.append(1);nail.append((i,j));bounds.append(bx)
 N=len(loc);lo=[];hi=[];ig=[];R=[];lower=[];upper=[]
 def var(l,h,b=False):i=len(lo);lo.append(l);hi.append(h);ig.append(int(b));return i
 def row(d,l=-np.inf,h=np.inf):R.append(d);lower.append(l);upper.append(h)
 def add(d,i,v):d[i]=d.get(i,0)+v
 for B in bounds:
  for a,b in B:var(a,b)
 act={i:var(0,1,1) for i in range(k*k,N)}
 row({j:1 for j in act.values()},require,require)
 for i in act:
  for dx,dy in itertools.product((-1,1),repeat=2):
   row({2*i:dx,2*i+1:dy},h=rc+dx*loc[i][0]+dy*loc[i][1])
 # Finite symmetry breaking: reflect candidate occupancy about center on each axis.
 # Reflection exchanges lattice cells i with k-2-i, keeping all bounds unchanged.
 for d in [0,1]:
  row({act[i]:loc[i][d]-L/2 for i in act},l=-1e-10)
 for i in range(N):
  for j in range(i):
   ks=(kind[i],kind[j]);h=(1. if ks[0]==ks[1] else .5+2**-.5)+margin
   axes=([(1.,0.),(0.,1.)] if 0 in ks else [])+([(2**-.5,2**-.5),(2**-.5,-2**-.5)] if 1 in ks else [])
   opts=[];skip=False
   for ax in axes:
    for sgn in (-1,1):
     v=[sgn*q for q in ax];d={2*i:v[0],2*i+1:v[1],2*j:-v[0],2*j+1:-v[1]}
     mn=sum(vv*(lo[col] if vv>=0 else hi[col]) for col,vv in d.items())
     mx=sum(vv*(hi[col] if vv>=0 else lo[col]) for col,vv in d.items())
     if mn>=h+1e-12:skip=True;break
     if mx>=h-1e-12:opts.append((d,mn))
    if skip:break
   if skip:continue
   if len(opts)==1 and i not in act and j not in act: row(opts[0][0],l=h);continue
   if len(opts)==1:
    d,mn=opts[0];rel=h-mn;ng=0
    for t in (i,j):
     if t in act:ng+=1;add(d,act[t],-rel)
    row(d,l=h-ng*rel);continue
   choice={};ng=0
   for t in (i,j):
    if t in act:ng+=1;add(choice,act[t],-1)
   for d,mn in opts:
    u=var(0,1,1);choice[u]=1;add(d,u,-(h-mn));row(d,l=mn)
   row(choice,l=1-ng)
 rs=[];cs=[];vs=[]
 for ir,coeff in enumerate(R):
  for col,val in coeff.items():
   if val: rs.append(ir);cs.append(col);vs.append(val)
 a=coo_array((vs,(np.array(rs,dtype=np.int32),np.array(cs,dtype=np.int32))),shape=(len(R),len(lo))).tocsc()
 start=time.monotonic()
 sol=milp(np.zeros(len(lo)),integrality=np.array(ig),bounds=Bounds(lo,hi),constraints=LinearConstraint(a,lower,upper),options={'time_limit':timeout,'mip_rel_gap':0})
 tm=time.monotonic()-start
 result=dict(n=n,L=L,margin=margin,required_rotated=require,axis_nails=k*k,all_cell_count=(k+1)**2,wall_admissible_cells=len(act),edge_or_corner_cells_retained=sum(int(nail[i][0] in (-1,k-1) or nail[i][1] in (-1,k-1)) for i in act),binaries=sum(ig),variables=len(lo),constraints=len(R),solver=sol.message,time_seconds=tm,time_limit_seconds=timeout)
 if sol.x is not None:
  xy=sol.x[:2*N].reshape(-1,2);pts=[(xy[i,0],xy[i,1],kind[i]*np.pi/4) for i in range(N) if i not in act or sol.x[act[i]]>.5];p=np.array(pts)
  if len(p)!=n:result['bad_count']=len(p);return result
  raw=[tuple(repr(float(z)) for z in row) for row in p];pol,rows=polish(p);result.update(unpolished_routes=routes(raw),LP=pol,LP_routes=routes(rows) if rows else None,witness=rows)
 return result
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('n',type=int);p.add_argument('L',type=float);p.add_argument('timeout',type=float);p.add_argument('output',type=Path);a=p.parse_args()
 res=run(a.n,a.L,a.timeout);a.output.write_text(json.dumps(res,indent=2));print({k:v for k,v in res.items() if k!='witness'},flush=True)
