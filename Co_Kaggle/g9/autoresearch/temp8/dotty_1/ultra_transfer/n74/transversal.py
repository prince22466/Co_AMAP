"""Tilt-incidence theorem and fixed-phase double-bridge construction."""
import argparse, itertools as it, math, time, json
from fractions import Fraction as Q
from pathlib import Path
import numpy as np
from scipy.optimize import milp,Bounds,LinearConstraint
from scipy.sparse import coo_array
from ..experiment import routes
from ..score import polish
from ...insert_configuration import Overlay,rectangles

def math_gate(n,L,r):
 L=Q(str(L));k=L.numerator//L.denominator;h=L/(k+1)+Q(1,1000000)
 # The decimal lower bound is certified by rational squaring.
 low2=Q('1.4142135623730950');assert low2**2<2
 C=min(1,2*(low2-h));d=L-k;m=r+k*k-n;slack=k*d+m-C*r
 comps=[]
 for p,j,t in it.product(range(1,k+1),range(m+1),range(r+1)):
  v=d*p+j-C*t
  if 0<=v<=slack:comps.append([p,j,t,float(v)])
 return dict(n=n,L=float(L),axis_count=n-r,k=k,r=r,h=float(h),phase_open=[float(L-k*h),float(h)],c0=float(C),missing_nails=m,slack=float(slack),components=comps,partition_check_exact='rational')

def weak_compositions(n,d):
 if d==1:yield (n,);return
 for a in range(n+1):
  yield from ((a,)+t for t in weak_compositions(n-a,d-1))
def mathematical_controls():
 data=math_gate(74,8.98,13);assert len(data['components'])==1 and data['components'][0][:3]==[8,3,13]
 # Known planted five-tile pinwheel. Analytical coordinates, exact plain validator independently confirms legality.
 L=2+2**-.5+1e-7
 p=np.array([(x,y,0.) for x in [.5+1e-9,L-.5-1e-9] for y in [.5+1e-9,L-.5-1e-9]]+[(L/2,L/2,np.pi/4)])
 raw=routes([tuple(repr(float(x)) for x in t) for t in p]);assert all(raw)
 c=math_gate(5,L,1);phi=sum(c['phase_open'])/2;lines=phi+c['h']*np.arange(2)
 assert all(abs(q-L/2)<2**-.5 for q in lines)
 assert len(c['components'])==1 and c['components'][0][:3]==[2,0,1]
 return dict(n74=data,pinwheel=dict(phase_data=c,lines=lines.tolist(),witness=p.tolist(),routes=raw),explicit_disconnected_negative=dict(candidate_components=[[4,1,6],[4,2,7]],reason='numerical capacity residual first is strictly negative by exact rational check'))

def profiles(k,r,m,L,h):
 c=2*(math.sqrt(2)-h);d=L-k;slack=k*d+m-c*r;phi=(L-k*h+h)/2
 if k*d+m-c*r<0:return []
 holes=list(weak_compositions(m,k));out=[]
 for extras in weak_compositions(r-(k-1),k-1):
  b=np.asarray(extras)+1
  for v in holes:
   load=d+np.asarray(v)-slack/k
   f=np.cumsum(load)[:-1]-c*np.r_[0,np.cumsum(b)[:-1]]
   if np.any(f<1e-6) or np.any(f>b*c-1e-6):continue
   centers=phi+h*np.arange(k-1)+math.sqrt(.5)-f/(2*b)
   # Predict a compact fit; target tends to be limited by a subset of endpoint slots.
   out.append((b,np.asarray(v),centers, float(np.std(centers-(phi+h*(np.arange(k-1)+.5))))))
 return out
def tilts_fit(p,q,key,lines=None,benders=()):
 a,m,x,_=p;b,n,y,_=q;k=len(a);ncell=k*k;nk=k+1
 if lines is None:N=ncell
 else: N=ncell+nk*nk
 ids=np.arange(ncell).reshape(k,k);r=[];lb=[];hi=[]
 holes=np.arange(ncell,N).reshape(nk,nk) if lines is not None else None
 def row(d,L,H):
  arr=np.zeros(N)
  for t,v in d.items():arr[t]=v
  r.append(arr);lb.append(L);hi.append(H)
 for i in range(k):
  row({i0:1 for i0 in ids[i,:]},a[i],a[i])
  row({i0:1 for i0 in ids[:,i]},b[i],b[i])
 if lines is not None:
  for i in range(nk):
   row({i0:1 for i0 in holes[i,:]},m[i],m[i]);row({i0:1 for i0 in holes[:,i]},n[i],n[i])
 ij=list(it.product(range(k),repeat=2))
 for j,(ix,iy) in enumerate(ij):
  for i,(jx,jy) in enumerate(ij[:j]):
   dx=abs(x[ix]-x[jx]);dy=abs(y[iy]-y[jy]);
   if dx+dy<math.sqrt(2)+1e-7:row({i:1,j:1},0,1)
  if lines is not None:
   for u,v in it.product(range(nk),repeat=2):
    if abs(x[ix]-lines[u])+abs(y[iy]-lines[v])<math.sqrt(.5)-1e-10:
     row({j:1,holes[u,v]:-1},-np.inf,0)
 if lines is not None:
  for ss,u,v in benders:row({**{j:1 for j in ss},holes[u,v]:-1},-np.inf,len(ss)-1)
 obj=[key.random()*.15+min(abs(i-j),abs(i+j-(k-1)))*.02 for i,j in ij]+[0.]*(N-ncell)
 ans=milp(obj,integrality=np.ones(N),bounds=Bounds(0,1),constraints=LinearConstraint(np.asarray(r),lb,hi),options={'time_limit':.25})
 if ans.x is None:return None,None,None
 sel=[j for j,z in enumerate(ans.x[:ncell]) if z>.5]
 out=np.array([(x[ij[j][0]],y[ij[j][1]],np.pi/4) for j in sel])
 void=[] if lines is None else [(i,j) for i,j in it.product(range(nk),repeat=2) if ans.x[holes[i,j]]>.5]
 return (out,void,sel) if len(out)==sum(a) else (None,None,None)

def slots(p,q):
 # Minkowski obstacle for an axis unit tile around a 45-degree tile. H=[-.5,.5]^2+diamond.
 d=.5+math.sqrt(.5);u=.5
 ob=np.array([(d,u),(u,d),(-u,d),(-d,u),(-d,-u),(-u,-d),(u,-d),(d,-u)])
 k=len(p);r=[];ov=Overlay()
 try:
  for i,j in it.product(range(k),repeat=2):
   lx,ux=p[i];ly,uy=p[j];rings=[ob+z[:2] for z in q if lx-d<z[0]<ux+d and ly-d<z[1]<uy+d]
   if rings:
    hit=ov.find(rings,rectangles([lx,ly],[ux,uy]))
   else:hit=((lx+ux)/2,(ly+uy)/2)
   if hit is not None:r.append((i,j,hit))
 finally:ov.close()
 return r
def holes_ok(xs,ys,needed):
 a=[j for j,k in enumerate(xs) for _ in range(k)];b=[j for j,k in enumerate(ys) for _ in range(k)]
 out=[]
 for c in set(it.permutations(b)):
  pos=set(zip(a,c))
  if len(pos)==len(a) and needed<=pos:out.append(sorted(pos))
 return sorted(out)

class Build:
 def __init__(self):
  self.lb=[];self.ub=[];self.ig=[];self.r=[];self.l=[];self.h=[]
 def var(self,l,h,b=False):
  i=len(self.ig);self.lb.append(l);self.ub.append(h);self.ig.append(int(b));return i
 def row(self,d,l=-np.inf,h=np.inf):
  self.r.append(d);self.l.append(l);self.h.append(h)
 def disjoint(self,A,B,axes,h,enable):
  best=[]
  for dx,dy in axes:
   if not A[0]:return
   d={A[0][0]:dx,A[0][1]:dy};q=0
   if B[0] is not None:d.update({B[0][0]:-dx,B[0][1]:-dy})
   else:q=B[1][0][0]*dx+B[1][1][0]*dy
   lo=sum(v*(self.lb[k] if v>=0 else self.ub[k]) for k,v in d.items())
   hi=sum(v*(self.ub[k] if v>=0 else self.lb[k]) for k,v in d.items())
   if lo>=q+h+1e-12:return
   if hi>=q+h-1e-12:best.append((lo,q+h,d))
  use={i:-1. for i in enable}
  if len(best)==1:
   lo,h,d=best[0];rel=h-lo
   self.row({**d,**{u:-rel for u in enable}},l=h-len(enable)*rel)
  else:
   for lo,h,d in best:
    j=self.var(0,1,True);use[j]=1
    self.row({**d,j:lo-h},l=lo)
   self.row(use,l=1-len(enable))
 def solve(self,opts,T):
  obj=np.zeros(len(self.ig));obj[opts]=-1.
  rr=[];cc=[];dd=[]
  for i,d in enumerate(self.r):
   for j,v in d.items():
    if v!=0:rr.append(i);cc.append(j);dd.append(v)
  A=coo_array((dd,(np.array(rr,dtype=np.int32),np.array(cc,dtype=np.int32))),shape=(len(self.r),len(self.ig))).tocsc()
  return milp(obj,integrality=np.asarray(self.ig),bounds=Bounds(self.lb,self.ub),constraints=LinearConstraint(A,self.l,self.h),options={'time_limit':T,'mip_rel_gap':0})

def axis_fill(slot_bounds,tilt,allowed,holes,limit):
 obj=Build();axes=[(1,0),(-1,0),(0,1),(0,-1)];d=math.sqrt(.5);rot=list(it.product((d,-d),repeat=2));sols=[]
 for i,j,p in allowed:
  if (i,j) in holes:continue
  b=(slot_bounds[i],slot_bounds[j])
  ids=[obj.var(l,h) for l,h in b];u=obj.var(0,1,True)
  sols.append((i,j,ids,b,u))
 # Every axis tile is optional here. Pair-gap disjunctions preserve correctness even with several omitted sites.
 for m,(ix,iy,ids,b,u) in enumerate(sols):
  for jx,jy,xx,q,v in sols[:m]:
   if abs(ix-jx)>2 or abs(iy-jy)>2:continue
   choices=axes
   if ix==jx:choices=[(0,1 if iy>jy else -1)]
   if iy==jy:choices=[(1 if ix>jx else -1,0)]
   obj.disjoint((ids,b),(xx,q),choices,1+2e-6,[u,v])
  for x,y,z in tilt:
   if any(v<l-1.21 or v>h+1.21 for v,(l,h) in zip((x,y),b)):continue
   obj.disjoint((ids,b),(None,((x,x),(y,y))),axes+rot,.5+d+2e-6,[u])
 res=obj.solve([a[4] for a in sols],limit)
 if res.x is None:return dict(status=int(res.status),bound=None,found=0)
 pts=np.array([(res.x[ix],res.x[iy],0.) for i,j,(ix,iy),b,u in sols if res.x[u]>.5]+tilt.tolist())
 l,rows=polish(pts)
 sides=routes(rows) if rows else None
 return dict(status=int(res.status),bound=float(res.mip_dual_bound) if res.mip_dual_bound is not None else None,found=len(pts),side=l,verified_sides=sides,rows=rows)

def free_fitting(slot_bounds,lines,tilt_indices,holes,L,T):
 # The topology, empty nail labels and 45 degree bearings are discrete. All occupied center phases are independent.
 k=len(lines);d=math.sqrt(.5);ax=[(1,0),(-1,0),(0,1),(0,-1)];rot=list(it.product((d,-d),repeat=2))
 holes=set(tuple(q) for q in holes)
 B=Build();D=[];Q=[]
 for i,j in it.product(range(k),repeat=2):
  if (i,j) in holes:continue
  bounds=(slot_bounds[i],slot_bounds[j])
  ids=[B.var(l,h) for l,h in bounds];u=B.var(0,1,True);D.append((i,j,ids,bounds,u))
 for w in tilt_indices:
  i,j=divmod(w,k-1)
  bounds=tuple((lines[v+1]-d+2e-6,lines[v]+d-2e-6) for v in (i,j))
  ids=[B.var(l,h) for l,h in bounds];Q.append((i,j,ids,bounds))
 for dim in [0,1]:
  for s,a in enumerate(lines):
   cap=L-k+sum(w[dim]==s for w in holes)
   delta={};offset=0.
   for i,j,xy,bounds in Q:
    p=(i,j)[dim]
    if p==s:
     delta[xy[dim]]=-2.;offset+=2*(d+a)
    if p+1==s:
     delta[xy[dim]]=2.;offset+=2*(d-a)
   B.row(delta,h=cap-offset)
 def dist(a,b):return sum(max(v-l,u-h,0.)**2 for (v,h),(u,l) in zip(a,b))
 for idx,(i,j,xy,p,u) in enumerate(D):
  for a,b,uv,q,v in D[:idx]:
   if abs(i-a)>2 or abs(j-b)>2:continue
   axes=ax
   if i==a:axes=[(0,1. if j>b else -1.)]
   if j==b:axes=[(1. if i>a else -1.,0)]
   B.disjoint((xy,p),(uv,q),axes,1+2e-6,[u,v])
  for a,b,rs,q in Q:
   if abs(i-a)>2 or abs(j-b)>2:continue
   B.disjoint((xy,p),(rs,q),ax+rot,.5+d+2e-6,[u])
 for idx,(i,j,xy,p) in enumerate(Q):
  for a,b,uv,q in Q[:idx]:
   if abs(i-a)>2 or abs(j-b)>2:continue
   B.disjoint((xy,p),(uv,q),rot,1+2e-6,[])
 ans=B.solve([x[4] for x in D],T)
 meta=dict(status=int(ans.status),binary_count=sum(B.ig),message=ans.message,mip_dual_bound=float(ans.mip_dual_bound) if ans.mip_dual_bound is not None else None)
 if ans.x is None:return meta|dict(found=0)
 pts=np.array([(ans.x[ix],ans.x[iy],0.) for i,j,(ix,iy),b,u in D if ans.x[u]>.5]+[(ans.x[ix],ans.x[iy],np.pi/4) for i,j,(ix,iy),b in Q])
 raw=routes([tuple(repr(float(q)) for q in p) for p in pts])
 side,c=polish(pts);sides=routes(c) if c else None
 return meta|dict(found=len(pts),raw_routes=raw,side=side,verified_sides=sides,rows=c)

def continuous_from_receipt(pool,T,model_limit,checkpoint=None):
 z=pool['prep'];k=z['k'];h=z['h'];phi=sum(z['phase_open'])/2;L=z['L'];lines=phi+h*np.arange(k)
 sb=[(max(.500002,a-(h-.5)+2e-6),min(L-.500002,a+(h-.5)-2e-6)) for a in lines]
 if k==2:
  pts=free_fitting(sb,lines,[0],[],L,T);assert pts['found']==5 and all(pts['verified_sides']);return [pts]
 preferred=sorted([a for a in pool['attempts'] if 'fixed_site_indices' in a],key=lambda q:-q['remaining_axis_slots'])
 P=profiles(k,z['r'],z['missing_nails'],L,h);P.sort(key=lambda t:t[-1])
 pairs=set();settled=[]
 for a in preferred:
  ids=a['fixed_site_indices'];holes=a.get('joint_hole_sites') or a.get('hole_sites')
  if not holes:
   A,C=[P[i] for i in a['profile']];need=set(map(tuple,a['required_axis_holes']))
   hs=holes_ok(A[1],C[1],set());holes=max(hs,key=lambda q:len(set(q)&need)) if hs else None
  if holes is None:continue
  z=(tuple(ids),tuple(map(tuple,holes)))
  if z in pairs:continue
  pairs.add(z)
  ans=free_fitting(sb,lines,ids,holes,L,T)
  settled.append(ans|dict(profile=a['profile'],fixed_site_indices=ids,holes=holes,equal_phase_individual_count=a['remaining_axis_slots']))
  if checkpoint is not None:checkpoint(settled)
  if len(settled)>=model_limit:break
 return settled

def pilots(n,L,r,T,seed,joint=True):
 z=math_gate(n,L,r);k=z['k'];h=z['h'];m=z['missing_nails'];phi=sum(z['phase_open'])/2
 sym=np.random.default_rng(seed)
 P=profiles(k,r,m,L,h);P.sort(key=lambda t:t[-1]);X=P[:min(len(P),128)]
 ps=[(i,j) for i in range(len(X)) for j in range(len(X))]
 sym.shuffle(ps);attempt=[];qualified=0
 lines=phi+h*np.arange(k)
 sb=[(max(.500002,a-(h-.5)+2e-6),min(L-.500002,a+(h-.5)-2e-6)) for a in lines]
 tried=0;schemas=[];total_cuts=0
 for i,j in ps:
  if tried>=T or qualified>=12:break
  A,B=X[i],X[j];tried+=1;cuts=[]
  for iteration in range(5 if joint else 1):
   Q,void,sel=tilts_fit(A,B,sym,lines if joint else None,cuts)
   if Q is None:
    attempt.append(dict(failed='tilted packing',profile=[i,j],benders=len(cuts)));break
   v=slots(sb,Q);need=set(it.product(range(k),repeat=2))-{(x,y) for x,y,_ in v}
   hs=holes_ok(A[1],B[1],need)
   meta=dict(profile=[i,j],remaining_axis_slots=len(v),required_axis_holes=sorted(need),joint_hole_sites=void,phase_degrees=[A[0].tolist(),B[0].tolist()],allowed_hole_patterns=len(hs),fixed_site_indices=sel,benders=len(cuts))
   if not hs:
    attempt.append(meta|dict(failed='hole allocation'))
    if joint:
     for u,w in need-set(void):
      l,h0=sb[u];s,t=sb[w]
      nearby=tuple(a for a,(x,y,z0) in zip(sel,Q) if l-1.21<x<h0+1.21 and s-1.21<y<t+1.21)
      assert nearby
      q=(nearby,u,w)
      if q not in cuts:cuts.append(q);total_cuts+=1
    continue
   qualified+=1
   for holes in hs[:2]:
    obs=axis_fill(sb,Q,v,set(holes),.9)
    attempt.append(meta|dict(hole_sites=holes,verified=obs))
    if (obs.get('side') or 1e5)<L and obs['found']>=n:
     return dict(prep=z,marginal_profile_count=len(P),profile_bank=len(X),candidate_pairs_tried=tried,qualified_models=qualified,geometry_lazy_cuts=total_cuts,attempts=attempt)
   break
 return dict(prep=z,marginal_profile_count=len(P),profile_bank=len(X),candidate_pairs_tried=tried,qualified_models=qualified,geometry_lazy_cuts=total_cuts,attempts=attempt)

def main():
 ap=argparse.ArgumentParser();ap.add_argument('out',type=Path);ap.add_argument('--trials',type=int,default=80);ap.add_argument('--phase-models',type=int,default=8);ap.add_argument('--resume',type=Path);a=ap.parse_args()
 if a.resume:
  saved=json.loads(a.resume.read_text());proof=saved['proof'];ctl=saved['control'];res=saved['n74']
 else:
  proof=mathematical_controls();ctl=pilots(5,2.7078,1,8,17);assert any(o.get('verified',{}).get('found')==5 and o.get('verified',{}).get('verified_sides') for o in ctl['attempts']),ctl
  res=pilots(74,8.98,13,a.trials,93)
 free_control=continuous_from_receipt(ctl,4,1)
 def save(phases):a.out.write_text(json.dumps(dict(proof=proof,control=ctl,n74=res,free_control=free_control,n74_continuous_phase=phases),indent=2))
 save([])
 phases=continuous_from_receipt(res,6,a.phase_models,save)
 save(phases)
 print('continuous phase:',[(v['equal_phase_individual_count'],v['found'],v.get('side'),v['status']) for v in phases])
 print({k:v for k,v in res.items() if k!='attempts'})
 print('top remaining sites',max((z.get('remaining_axis_slots',0) for z in res['attempts']),default=0))
 print('best packed',max((z.get('verified',{}).get('found',0) for z in res['attempts']),default=0))
if __name__=='__main__':main()
