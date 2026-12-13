"""Release both continuous phases in the four paired shallow-bridge topologies."""
import argparse, itertools as it, math, json
from pathlib import Path
import numpy as np
from scipy.optimize import linprog
from .design import L,k,h,P,angle,high_angle,hw,prod,cs,ss,sbounds,Build
from ..experiment import routes
from ..score import polish
from ...insert_configuration import Overlay,rectangles
def prepare(w,t,dim,g=2e-6):
  a=(math.cos(t)+math.sin(t))/2;near=[i for i,p in enumerate(P) if abs(p-w)<a-1e-10]
  if len(near)==2:
    i,j=near;assert i+1==j
    b=float((cs-ss)/2) if t==angle else 0
    z=float(prod) if t==angle else .5
    lo=max(P[j]-a,P[i]+b)+g;hi=min(P[i]+a,P[j]-b)-g
    D={i:(-1/z,(a+P[i])/z),j:(1/z,(a-P[j])/z)}
  else:
    i,=near;p=P[i]
    if t==angle:
      assert dim==1
      b=min(float((cs-ss)/2),float(h)-a)
      lo=p-b+g;hi=p+b-g;D={i:(0.,1/float(cs))}
    else:
      sign=1 if w>=p else -1
      lo,hi=(p,p+float(h)-a-g) if sign>0 else (p-float(h)+a+g,p)
      D={i:(-2*sign,2*(a+sign*p))}
  q=(max(lo,a+g),min(hi,float(L)-a-g));assert q[0]<q[1],(w,t,dim,q)
  return q,D
def axes(t,u):
 z=[]
 for a in [t,u]:
  c,s=math.cos(a),math.sin(a);z.extend([(c,s),(-s,c),(-c,-s),(s,-c)])
 return z
def gap(a,b):
 return sum(max(0,l-y,x-u)**2 for (l,u),(x,y) in zip(a,b))
def clip(poly,v,T):
 out=[]
 for p,q in zip(poly,poly[1:]+poly[:1]):
  a=p@v-T;b=q@v-T
  if a<=0:out.append(p)
  if (a<0<b) or (a>0>b):out.append(p+(q-p)*a/(a-b))
 return out

def lp_gate(Z,holes):
 # First refine each special center interval in the projected mass relaxation.
 refined=[list(box) for ids,box,a,maps in Z]
 for dim in [0,1]:
  A=np.zeros((k,len(Z)));b=np.array([float(L-k)+sum(z[dim]==i for z in holes) for i in range(k)])
  for j,(_,box,a,maps) in enumerate(Z):
   for i,(w,constant) in maps[dim].items():A[i,j]=w;b[i]-=constant
  interval=[tuple(zz[dim]) for zz in refined]
  # Relax continuous line inequalities by much more than float assembly noise.
  b+=1e-8
  for i in range(len(Z)):
   p=np.zeros(len(Z));p[i]=1
   q=linprog(p,A_ub=A,b_ub=b,bounds=interval,method='highs')
   r=linprog(-p,A_ub=A,b_ub=b,bounds=interval,method='highs')
   if not q.success or not r.success:return None
   refined[i][dim]=(max(interval[i][0],q.fun-1e-7),min(interval[i][1],-r.fun+1e-7))
 return refined
def bound_sites(H,Z,refined):
 # Axis center in the invariant intersection of a tile's collision region
 # over its entire LP-enlarged center rectangle. Union these regions.
 ov=Overlay();out=[]
 try:
  for i,j,xy,q,u in H:
   ring=[np.asarray(z) for z in rectangles([q[0][0],q[1][0]],[q[0][1],q[1][1]])]
   obstacles=[]
   for (_,_,t,_),zb in zip(Z,refined):
    cut=ring
    for v in axes(0,t):
     v=np.array(v);a=math.atan2(v[1],v[0])
     H0=.5*(abs(math.cos(a))+abs(math.sin(a))+abs(math.cos(a-t))+abs(math.sin(a-t)))
     # Erode fixed collision halfspace to avoid relying on contacts/rounding.
     lim=H0+sum(w*(l if w>=0 else u0) for w,(l,u0) in zip(v,zb))-3e-7
     cut=clip(cut,v,lim)
     if not cut:break
    if len(cut)>=3:obstacles.append(np.array(cut))
   if obstacles and ov.find(obstacles,np.array(ring)) is None:out.append((i,j))
 finally:ov.close()
 return out
def main_fit(seed,T):
 B=Build();slots=sbounds();H=[];Z=[]
 holes={tuple(z) for z in seed['holes']}
 for i,j in it.product(range(k),repeat=2):
  if (i,j) in holes:continue
  q=[slots[i],slots[j]]
  ids=[B.var(l,u) for l,u in q];u=B.var(0,1,1);H.append((i,j,ids,q,u))
 for x,y,a in seed['tiles']:
  a0,f=prepare(x,a,0);a1,g=prepare(y,a,1)
  q=[a0,a1];ids=[B.var(l,u) for l,u in q]
  Z.append((ids,q,a,(f,g)))
 refined=lp_gate(Z,holes)
 if refined is None:return dict(status='mass_infeasible',count=0,bound=0)
 blocked=bound_sites(H,Z,refined)
 fixed_upper=74-len(blocked)
 for u,q,r in zip(Z,refined,range(len(Z))):
  ids,_,t,maps=u
  for j,(lo,hi) in zip(ids,q):B.lb[j]=lo;B.ub[j]=hi
  Z[r]=(ids,q,t,maps)
 for i,j,_,_,u in H:
  if (i,j) in blocked:B.ub[u]=0
 for dim in [0,1]:
  for i in range(k):
   rem=float(L-k)+sum(z[dim]==i for z in holes);z={}
   for xy,box,ang,maps in Z:
    f=maps[dim]
    if i in f:
     p,q=f[i];z[xy[dim]]=p;rem-=q
   B.row(z,h=rem)
 ax=axes(0.,0.)[:4]
 for j,(i,k0,xy,q,u) in enumerate(H):
  for a,b,uv,box,v in H[:j]:
   if gap(q,box)>2.00001:continue
   cand=ax
   if i==a:cand=[(0,1 if k0>b else -1)]
   if k0==b:cand=[(1 if i>a else -1,0)]
   B.disjoint((xy,q),(uv,box),cand,1+2e-6,[u,v])
  for uv,box,a,_ in Z:
   if gap(q,box)>2.00001:continue
   v=.5*(1+abs(math.cos(a))+abs(math.sin(a)))
   B.disjoint((xy,q),(uv,box),axes(0.,a),v+2e-6,[u])
 for j,(xy,q,a,_) in enumerate(Z):
  for uv,box,b,_ in Z[:j]:
   if gap(q,box)>2.00001:continue
   v=.5*(1+abs(math.cos(a-b))+abs(math.sin(a-b)))
   B.disjoint((xy,q),(uv,box),axes(a,b),v+2e-6,[])
 sol=B.solve([n[-1] for n in H],T)
 meta=dict(status=int(sol.status),message=sol.message,bound=float(14-sol.mip_dual_bound) if sol.mip_dual_bound is not None else None,binaries=sum(B.ig),invariant_site_upper=fixed_upper,invariant_blocked_sites=blocked)
 if sol.x is None:return meta|dict(count=0)
 x=sol.x
 q=np.asarray([(x[i],x[j],a) for (i,j),_,a,_ in Z]+[(x[i],x[j],0.) for _,_,(i,j),_,u in H if x[u]>.5])
 rawrows=[tuple(repr(float(a)) for a in b) for b in q];raw=routes(rawrows);side,rows=polish(q)
 return meta|dict(count=len(q),side=side,routes=routes(rows) if rows else None,witness=rows,raw_routes=raw,raw_witness=rawrows)
if __name__=='__main__':
 a=argparse.ArgumentParser();a.add_argument('input',type=Path);a.add_argument('output',type=Path);a.add_argument('--seconds',type=float,default=5.);o=a.parse_args()
 d=json.loads(o.input.read_text());out=[]
 for r in d['geometry_trials']:
  if not r.get('seed'):continue
  q=main_fit(r['seed'],o.seconds)
  print(r['i'],r['j'],q.get('count'),q.get('side'),q['status'],q['bound'],q.get('invariant_site_upper'),flush=True)
  out.append(dict(i=r['i'],j=r['j'],**q))
  o.output.write_text(json.dumps(out,indent=2))
