"""One-birth soft continuation with optional conservative missing-area transport."""
from pathlib import Path
import math, json, hashlib, argparse
import numpy as np
from scipy.optimize import minimize
from autoresearch.common.geometry import groups
from ..experiment import routes
from ..score import polish
from ...vacancy_relax import repair_uniform
from ...insert_configuration import Overlay, rectangles, fixed_vertices
from ...contact_slope import vertices
PIN='ecadd035ce47f529b11fcf64a8e96d741617e8d397a5e2d62da9e6faf6680616'
PAD=1e-8

def pack_box(donor,L):
  p=donor.copy();v=fixed_vertices(p);lo=v.min((0,1));hi=v.max((0,1))
  assert max(hi-lo)<L
  p[:,:2]+=.5*(L-lo-hi)
  return p

def candidate(overlay,donor,L,theta,size,domain=None):
  v=vertices(np.array([[0.,0.,theta]]))[0]*size
  w=float(np.max(abs(v)))+PAD
  low=np.array((w,w));high=np.array((L-w,L-w))
  if domain is not None: low=np.maximum(low,domain[0]);high=np.minimum(high,domain[1])
  if np.any(low>=high):return None
  hv=fixed_vertices(donor)
  sums=(hv[:,:,None,:]+v[None,None,:,:]).reshape(-1,16,2)
  # Vertex hulls are independent of obstacle_rings' assumption of unit sides.
  from scipy.spatial import ConvexHull
  rings=[p[ConvexHull(p).vertices] for p in sums]
  try:pt=overlay.find(rings,rectangles(low,high))
  except RuntimeError as err: return None
  return (*pt,theta) if pt is not None else None

def starts(donor,L,N=24,domain=None):
  ov=Overlay();out=[]
  try:
   for j in range(N):
    angle=j*np.pi/(2*N);lo=.001;hi=1.0;pt=None
    for _ in range(22):
     if hi-lo<3e-7:break
     m=(lo+hi)/2;b=candidate(ov,donor,L,angle,m,domain)
     if b is not None:lo=m;pt=b
     else:hi=m
    if pt is not None:out.append((j,float(lo),float(hi),pt))
  finally:ov.close()
  return sorted(out,key=lambda a:-a[1])

class Fit:
 def __init__(self,n,L): self.i,self.j=np.triu_indices(n,1);self.n=n;self.L=L
 def eval(self,flat,sizes,g=True):
  p=flat.reshape(-1,3);xy=p[:,:2];a=p[:,2];n=len(a);i,j=self.i,self.j;d=xy[j]-xy[i]
  c,s=np.cos(a),np.sin(a);w=(abs(c)+abs(s))*.5*sizes
  l=np.maximum(0,w[:,None]+PAD-xy);r=np.maximum(0,xy+w[:,None]+PAD-self.L)
  u=np.stack((c,s),axis=-1);v=np.stack((-s,c),axis=-1)
  axes=np.stack((u[i],v[i],u[j],v[j]),axis=1)
  D=np.einsum('nk,nak->na',d,axes)
  da=a[j]-a[i];C=np.cos(da);S=np.sin(da);h=abs(C)+abs(S)
  si,sj=sizes[i],sizes[j]
  m0=.5*(si+h*sj);m1=.5*(sj+h*si)
  sep=abs(D)-np.stack((m0,m0,m1,m1),axis=1);k=np.argmax(sep,axis=1);idx=np.arange(len(i))
  pD=D[idx,k];best=sep[idx,k];pen=np.maximum(0,PAD-best)
  if not g:return max(float(np.max(l)),float(np.max(r)),float(np.max(pen))),best
  # The exact subgradient of the highest gap; branch face can change every evaluation.
  energy=np.sum(l*l)+np.sum(r*r)+np.dot(pen,pen)
  q=np.column_stack(((r-l)*2,sizes*(-s*np.sign(c)+c*np.sign(s))*(l+r).sum(axis=1)))
  W=2*pen;sg=np.sign(pD)
  gx=(W*sg)[:,None]*axes[idx,k]
  daH=-S*np.sign(C)+C*np.sign(S)
  ddA=.5*W*np.where(k<2,sj,si)*daH
  der=np.stack((v[i],-u[i],v[j],-u[j]),axis=1)
  rot=-W*sg*np.einsum('ni,ni->n',d,der[idx,k])
  for z in range(2):
   q[:,z]+=np.bincount(i,weights=gx[:,z],minlength=n)-np.bincount(j,weights=gx[:,z],minlength=n)
  q[:,2]+=np.bincount(i,weights=-ddA+np.where(k<2,rot,0),minlength=n)+np.bincount(j,weights=ddA+np.where(k>=2,rot,0),minlength=n)
  return float(energy),q.ravel()
 def fit(self,p,sizes,T):
  a=minimize(lambda z:self.eval(z,sizes),p.ravel(),jac=True,method='L-BFGS-B',
             options=dict(maxiter=T,maxfun=int(T*2.7),ftol=3e-18,gtol=5e-10,maxls=40))
  q=a.x.reshape(-1,3);err,g=self.eval(a.x,sizes,False)
  return q,err,int(a.nfev)
 def adjacent(self,p,size,last):
  _,g=self.eval(p.ravel(),size,False)
  h=np.where(self.i==last,self.j,np.where(self.j==last,self.i,-1))
  return [int(h[z]) for z in np.argsort(g,kind='stable') if h[z]>=0]
 def topo(self,p,size,orig):
  _,z=self.eval(p.ravel(),size,False)
  if orig is not None:return [int(sum(z<.015)),int(sum((z<.015)!=orig))]
  return z<.015
def examine(p):
  side,rows=polish(p)
  if side is None:
   q,uniform=repair_uniform(p)
   if uniform is not None:
    rows=[tuple(repr(float(v)) for v in x) for x in q];s=routes(rows)
    if all(v is not None for v in s):return max(map(float,s)),rows,s
   return None,None,None
  s=routes(rows)
  if not all(v is not None for v in s):return None,None,None
  return max(map(float,s)),rows,s

def area_size(n,index,area):
  l=np.ones(n);l[index]=math.sqrt(max(.0,1-area));return l

def run(donor,L,sample,arm,budget,seed,squeeze=None):
  j,start,hi,pt=sample;n=len(donor)+1;ins=n-1;d0=1-(start*(.9999))**2;d=d0
  p=np.vstack((donor.copy(),pt));f=Fit(n,L);one=np.ones(n);rng=np.random.default_rng(seed)
  g0=f.topo(p,one,None);archive=[];moves=0;N=0;best=None;bd=d0;last=ins;previous=-1
  def step(q,size,T):
   nonlocal N
   q,e,u=f.fit(q,size,T);N+=u
   return q,e
  def record(q):
   nonlocal best
   l,rows,s=examine(q)
   if l is not None and (best is None or l<best[0]):best=(l,rows,s)
  def record_soft(q,err):
   nonlocal archive
   archive.append((err,q.copy()))
   archive.sort(key=lambda t:t[0]);archive=archive[:5]
  qw,ew=step(p,one,min(450,budget//3));record_soft(qw,ew)
  if arm=='direct':
   turns=0
   while N<budget:
    q=qw.copy() if turns%2 else p.copy()
    if turns:
     q[:,:2]+=rng.normal(0,.01+min(.08,.005*turns),q[:,:2].shape)
     q[:,2]+=rng.normal(0,.04+min(.18,.015*turns),n)
    q,e=step(q,one,min(450,budget-N));record_soft(q,e);turns+=1
    if e<3e-8: break
  else:
   jump=.1;vertex=0;flat=0;moves=0
   q=p.copy()
   if arm=='forced':
    # Independently exercise transport even when the stall-trigger would not select it.
    for dest in f.adjacent(p,area_size(n,last,d),last)[:3]:
     alt=p.copy();old=last;broken=False
     for frac in [0,1/6,1/3,1/2,2/3,5/6,1]:
      sizes=np.ones(n);sizes[old]=math.sqrt(1-d*(1-frac));sizes[dest]=math.sqrt(1-d*frac)
      alt,e=step(alt,sizes,130)
      if e>3e-6 or N>budget-800:broken=True;break
     if not broken:
      q=alt;last=dest;previous=old;moves+=1
      # Attempt a second constant-area swap only after the first completed.
      break
   while N<budget-350 and d>1e-10 and flat<7:
    target=max(0.,d-jump)
    qtry,e=step(q,area_size(n,last,target),min(420,budget-N-200))
    if target==0:record_soft(qtry,e)
    if e<=1e-6:
     q=qtry;d=target;bd=min(bd,d);jump=min(.15,jump*1.35);flat=0
    else:
     jump*=.5;flat+=1
     if jump>.012:continue
     kickcount=min(4,int(budget/(N+1))+1)
     if arm in ('transport','forced'):
      opts=[h for h in f.adjacent(q,area_size(n,last,d),last) if h not in [last,previous]]
      for dest in opts[:kickcount]:
       proposal=q.copy();block=False
       for frac in [1/3,2/3,1]:
        size=np.ones(n);size[last]=math.sqrt(1-d*(1-frac));size[dest]=math.sqrt(1-d*frac)
        proposal,k=step(proposal,size,min(175,budget-N))
        if k>2e-6 or N>=budget-200:block=True;break
       if not block:
        q=proposal;previous=last;last=dest;jump=.055;moves+=1
        break
     else:
      # Equal-budget same-defect scheduled kick; no tile-size degree changes.
      alt=q.copy();alt[:,:2]+=rng.normal(0,.028,alt[:,:2].shape);alt[:,2]+=rng.normal(0,.07,n)
      alt,k=step(alt,area_size(n,last,d),min(500,budget-N-200))
      if k<1e-6:q=alt;jump=.055
     # Don't prematurely end on a hop; use a fixed overall budget.
     flat=min(flat,4)
   if N<budget:
    final,e=step(q,one,min(900,budget-N));record_soft(final,e)
  extras=[]
  if squeeze is not None:
   for _,u in archive[:2]:
    q=u.copy()
    for B in np.linspace(L,squeeze,5)[1:]:
     q,err,extra=Fit(n,float(B)).fit(q,one,180);N+=extra
    extras.append((err,q))
  for e,u in archive+extras:record(u)
  final=min(extras,key=lambda t:t[0])[1] if extras else archive[0][1]
  displaced=np.linalg.norm(final[:-1,:2]-donor[:,:2],axis=1)
  rotated=np.max(abs((final[:-1,2]-donor[:,2]+np.pi/4)%(np.pi/2)-np.pi/4))
  return dict(arm=arm,start_trial=j,frozen_size=start,angle=float(pt[2]),nfev=N,minimum_area_missing=bd if arm!='direct' else None,defect_moves=moves,raw_overlap_peak=archive[0][0],max_old_center_change=float(max(displaced)),max_old_angle_change=float(rotated),contact_edge_changes=f.topo(final,one,g0)[1],side=best[0] if best else None,rows=best[1] if best else None,routes=best[2] if best else None)

def gradient():
 rng=np.random.default_rng(832)
 f=Fit(8,3.8);p=rng.uniform(-.13,3.8,(8,3));sizes=rng.uniform(.66,1,8)
 v,g=f.eval(p.ravel(),sizes);points=np.eye(24)*1e-6;q=p.ravel()
 measured=np.array([(f.eval(q+h,sizes)[0]-f.eval(q-h,sizes)[0])/2e-6 for h in points])
 err=float(max(abs(g-measured)));assert err<7e-7,err
 return err

def main():
 ap=argparse.ArgumentParser();ap.add_argument('model',choices=['control','planted','windowed','n30']);ap.add_argument('out',type=Path);ap.add_argument('--L',type=float);ap.add_argument('--N',type=int,default=24);ap.add_argument('--trials',type=int,default=9);ap.add_argument('--budget',type=int,default=5800)
 ap.add_argument('--baseline',type=Path,default=Path('submissions/submission_13.csv'))
 ap.add_argument('--baseline',type=Path,default=Path('submission_13.csv'));ap.add_argument('--arms',default='direct,growth,transport');ap.add_argument('--squeeze-to',type=float);a=ap.parse_args();L=a.L or (3.78 if a.model!='n30' else 5.995);digest=None
 if a.model=='control':donor=np.array([(i,j,0.) for i in range(3) for j in range(3)])
 elif a.model in ('planted','windowed'):
  r=2+2**-.5
  corners=[(x,y,0.) for x in [.69,r-.69] for y in [.69,r-.69]]
  frame=[(r+.5,.5,0.),(r+.5,1.5,0.),(r+.5,2.5,0.),(.5,r+.5,0.),(1.5,r+.5,0.)]
  donor=np.array(corners+frame)
 else:
  file=a.baseline;digest=hashlib.sha256(file.read_bytes()).hexdigest();assert digest==PIN
  donor=np.array(dict(groups(file))[29],float)
 donor=pack_box(donor,L);results=starts(donor,L,a.N,domain=([1.0,1.0],[1.9,1.9]) if a.model=='windowed' else None);report=dict(squeeze_to=a.squeeze_to,control=a.model!='n30',model=a.model,n=len(donor)+1,box=L,pinned_s13_sha=digest,gradient_abs_error=gradient(),frozen_bearing_probes=results,records=[])
 if not results:raise RuntimeError('no cavity')
 # Let all mid- and high-quality distinct cavities compete, not only the best orientation.
 seed=[];used=[]
 for sample in results:
  j,l,u,pt=sample
  if any(np.linalg.norm(np.asarray(pt[:2])-np.asarray(w[:2]))<.16 and min(abs(pt[2]-w[2]),np.pi/2-abs(pt[2]-w[2]))<.18 for w in used):continue
  if l<.25:continue
  seed.append(sample);used.append(pt)
  if len(seed)>=a.trials:break
 for target in seed:
  for arm in a.arms.split(','):
   record=run(donor,L,target,arm,a.budget,target[0]+601,a.squeeze_to)
   report['records'].append(record);a.out.write_text(json.dumps(report,indent=2))
   print({k:v for k,v in record.items() if k not in ('rows','routes')},flush=True)
if __name__=='__main__':main()
