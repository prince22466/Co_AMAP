"""Two aspect-Pareto pinwheel ladders: continuous translations vs independent bank stitch."""
import argparse,hashlib,itertools as it,math,json,time
from pathlib import Path
import numpy as np
from scipy.optimize import Bounds, LinearConstraint, milp,linprog
from scipy.sparse import coo_array
from ..interlock_overlay import ChunkedOverlay,fit
from ..insert_configuration import Overlay,fixed_vertices,center_insert
from ..ultra_transfer.experiment import routes
from ..ultra_transfer.score import polish
from autoresearch.common.geometry import groups
from autoresearch.common.score_official import verify
PIN='ecadd035ce47f529b11fcf64a8e96d741617e8d397a5e2d62da9e6faf6680616'
PAD=2e-7
def height(W,t):
 c,s=math.cos(t),math.sin(t);C=.5*(1+c+s)+PAD;a=(W-1)/2-PAD
 b=max((C-c*a)/s,(C-s*a)/c)
 return max(2+4*PAD,1+2*(b+PAD))
def module(W,t,phase):
 H=height(W,t);P=[(.5+PAD,.5+PAD,0.),(W-.5-PAD,.5+PAD,0.),(.5+PAD,H-.5-PAD,0.),
 (W-.5-PAD,H-.5-PAD,0.),(W/2,H/2,t)]
 for j in range(2):
  b=.5+PAD+phase[j]*(W-2-2*PAD)
  P.extend([(b,H+j+.5+(j+1)*PAD,0.),(b+1+PAD,H+j+.5+(j+1)*PAD,0.)])
 return np.asarray(P)
def opposite(A,L):
 q=A.copy();q[:,:2]=L-q[:,:2];return q
def support(t,u):return .5*(1+abs(math.cos(t-u))+abs(math.sin(t-u)))
def axes(a,b):
 z=set()
 for t in (a,b,a+np.pi/2,b+np.pi/2):
  for s in (-1,1):
   q=(s*math.cos(t),s*math.sin(t))
   if tuple(round(v,10) for v in q) not in z:z.add(tuple(round(v,10) for v in q));yield q
def dotmin(bounds,v,ids,maximize):
 return sum(a*(bounds[i][int((a>=0)==maximize)]) for i,a in zip(ids,v))
class Solver:
 def __init__(self,pos,window,box):
  self.pos=pos.copy();self.n=len(pos);self.W=box
  poses=pos
  w=.5*(abs(np.cos(poses[:,2]))+abs(np.sin(poses[:,2])))
  xy=poses[:,:2]
  self.ij=np.triu_indices(len(pos),1)
  if np.isscalar(window):window=np.zeros(len(pos))+window
  self.b=[[k,l]for k,l in zip(np.maximum(xy-window[:,None],w[:,None]+PAD).ravel(),np.minimum(xy+window[:,None],box-w[:,None]-PAD).ravel())]
  self.ig=[0]*len(self.b);self.rows=[];self.lower=[];self.upper=[];self.bad=False
  if any(k>l for k,l in self.b):self.bad=True
 def row(self,d,min_=-np.inf,max_=np.inf):self.rows.append(d);self.lower.append(min_);self.upper.append(max_)
 def var(self,k,l,integer):
  n=len(self.b);self.b.append([k,l]);self.ig.append(int(integer));return n
 def build(self,branch=None):
  p=self.pos;a=p[:,2]
  if self.bad:return
  for i,j in zip(*self.ij):
   ids=[2*i,2*i+1,2*j,2*j+1];best=[]
   h=support(a[i],a[j])+PAD
   for dx,dy in axes(a[i],a[j]):
    vec=[dx,dy,-dx,-dy]
    lo=dotmin(self.b,vec,ids,False);hi=dotmin(self.b,vec,ids,True)
    if lo>h+1e-11:best=None;break
    if hi>=h-1e-11:best.append((lo,dx,dy))
   if best is None:continue
   if not best:self.bad=True;return
   if len(best)==1:
    lo,dx,dy=best[0];self.row(dict(zip(ids,[dx,dy,-dx,-dy])),min_=h);continue
   x={}
   for lo,dx,dy in best:
    k=self.var(0.,1.,True);x[k]=1.;self.row({**dict(zip(ids,[dx,dy,-dx,-dy])),k:lo-h},min_=lo)
   self.row(x,min_=1.)
 def solve(self,T):
  self.build()
  if self.bad:return None,dict(status='guarded_box_conflict',variables=len(self.ig))
  n=len(self.ig);r=[];c=[];v=[]
  for i,d in enumerate(self.rows):
   for j,w in d.items():
    if abs(w)>1e-15:r.append(i);c.append(j);v.append(w)
  A=coo_array((v,(np.asarray(r,dtype=np.int32),np.asarray(c,dtype=np.int32))),shape=(len(self.rows),n)).tocsc()
  result=milp(np.zeros(n),integrality=self.ig,bounds=Bounds(*np.array(self.b).T),constraints=LinearConstraint(A,self.lower,self.upper),options={'time_limit':T,'mip_rel_gap':0})
  return np.column_stack((result.x[:2*self.n].reshape(-1,2),self.pos[:,2])) if result.x is not None else None,dict(status=int(result.status),message=result.message,binaries=sum(self.ig))
def cert(P,L):
 rows=[tuple(repr(float(t)) for t in x)for x in P];z=routes(rows)
 if not all(z):return dict(raw=z,n=len(rows),unverified=True)
 a,b=polish(P);v=routes(b) if b else None
 return dict(n=len(rows),raw=z,side=max(map(float,z)),raw_witness=rows,polished=a,polished_routes=v,polished_witness=b,below_test_box=max(map(float,z))<L+1e-10)
def controls():
 W=2.61;t=math.pi/4;q=module(W,t,(0.,0.));r=cert(q,4.91);assert r['n']==9 and r['side']<4.85 and all(r['raw'])
 # Exact constructive that departs rigid side-by-side stitch: two 2×2 L trios fill a 3×2 in a zipper.
 X=np.array([(.5+PAD,.5+PAD,0.),(1.5+2*PAD,.5+PAD,0.),(.5+PAD,1.5+2*PAD,0.)])
 Y=np.array([(1.5+2*PAD,1.5+2*PAD,0.),(2.5+3*PAD,.5+PAD,0.),(2.5+3*PAD,1.5+2*PAD,0.)])
 p=cert(np.vstack((X,Y)),3.00001);assert p['n']==6 and p['side']<3.00001 and all(p['raw'])
 # The free-bank program must recover a legal near-border version of the same analytical zipper.
 ref=np.vstack((X,Y));lo=Solver(ref,.025,3.00001);a,s=lo.solve(2);assert a is not None
 m=cert(a,3.00001);assert all(m['raw'])
 return dict(aspect_control=r,zipper=p,free_stitch=m)
def search(bank,L,T):
 # Rigid both-module exact relative-translation screen; no common global phase.
 ov=ChunkedOverlay();out=[]
 try:
  for i,j in it.product(range(len(bank)),repeat=2):
   x,y=bank[i],bank[j];p,s,b=fit(ov,x,opposite(y,L),L)
   out.append([i,j,bool(p is not None),int(b)])
   if p is not None:return out,cert(p,L)
 finally:ov.close()
 return out,None
def runs(L,T):
 # 13 shape-independent designs near the analytic extreme, not S13 poses.
 base=[(2.62,45,0.),(2.66,45,0.),(2.71,45,0.),(2.77,45,0.),(2.81,45,.4),
       (2.65,40,0.),(2.73,40,.1),(2.81,40,.5),(2.89,40,.15),(2.74,35,.25),(2.81,35,.5),(2.89,35,.5),(2.95,32,.5)]
 bank=[module(W,np.deg2rad(t),(a,a)) for W,t,a in base]
 rigid,rp=search(bank,L,T)
 selected=[]
 # Match each ladder against itself and (complementary aspect) against a narrower or broader one.
 for i,j in [(0,0),(1,3),(2,2),(3,4),(1,6),(5,7),(6,8),(9,2),(9,7),(10,2),(10,9),(11,6),(12,2),(12,12)]:
  for mode in ('loose','countertilt','crossbank'):
   u=np.vstack((bank[i],opposite(bank[j],L)))
   if mode=='countertilt':u[[2,6,9,14],2]=np.deg2rad([-9,11,9,-11])
   if mode=='crossbank':u[[1,7,10,16],2]=np.deg2rad([10,-9,-10,9])
   model=Solver(u,.38 if mode=='loose' else .45,L);p,q=model.solve(T)
   rec=dict(i=i,j=j,mode=mode,**q)
   if p is not None:rec['witness']=cert(p,L)
   selected.append(rec)
 return bank,rigid,rp,selected
def main():
 a=argparse.ArgumentParser();a.add_argument('out',type=Path);a.add_argument('--baseline',type=Path,default=Path('submission_13.csv'));a.add_argument('--time',type=float,default=.6);o=a.parse_args()
 assert hashlib.sha256(o.baseline.read_bytes()).hexdigest()==PIN;D=dict(groups(o.baseline));controls_=controls();out=[]
 for n in (18,19):
  reference=float(verify((n,D[n]))[2]);L=reference-1e-6
  B,rigid,rp,selected=runs(L,o.time)
  largest=rp or next((p['witness'] for p in selected if p.get('witness') and not p['witness'].get('unverified')),None)
  mouth=[]
  if n==19 and largest:
   # Analytic 18-tile witness is grown only if it exists. Try every retained 18 endpoint (at most eight).
   ov=Overlay()
   try:
    for s in ([rp] if rp else [])+[p['witness'] for p in selected if p.get('witness') and not p['witness'].get('unverified')][:8]:
     P=np.array(s['raw_witness'],float);v=fixed_vertices(P)
     for a0 in np.arange(16)*np.pi/32:
      pos=center_insert(ov,v,L,a0)
      if pos is None:continue
      z=cert(np.vstack((P,pos)),L);mouth.append(z)
      if z.get('polished_routes') and max(map(float,z['polished_routes']))<reference:break
   finally:ov.close()
  r=dict(n=n,reference=reference,L=L,rigid=rigid,rigid_witness=rp,matched_stitch=selected,add_one=mouth)
  out.append(r);o.out.write_text(json.dumps(dict(control=controls_,records=out),indent=2))
  print(n,L,len(rigid),len(selected),sum('witness'in p for p in selected),len(mouth),flush=True)
if __name__=='__main__':main()
