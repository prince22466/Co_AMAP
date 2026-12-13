from pathlib import Path
import numpy as np,sys,json,hashlib,time,itertools
from scipy.spatial import cKDTree
from scipy.optimize import linprog
from scipy.sparse import coo_matrix
from refit import separating_axes
from transfer import read,length
from choose import align
from transfer_patch import serialize,verify,group
from decimal import Decimal as DD
H=Path(__file__).parent
def components(a,phi,lo,hi,kind,ctr):
 # Returns linear functions m*t+b; true support=maximum of active corner spans.
 # Consistent independent corner branches per edge/wall. t is a bearing delta.
 C=[lo,hi];u=a-phi
 for k in range(int(np.floor((u+lo)/(np.pi/2)))-1,int(np.ceil((u+hi)/(np.pi/2)))+2):
  t=k*np.pi/2-u
  if lo<t<hi:C.append(t)
 C=sorted(C);mid=[(x+y)*.5 for x,y in zip(C,C[1:])];ss={((1 if np.cos(u+t)>=0 else -1),(1 if np.sin(u+t)>=0 else -1)) for t in (mid or [lo])}
 res=[]
 for x,y in sorted(ss):
  F=lambda t:.5*(x*np.cos(u+t)+y*np.sin(u+t));df=lambda t:.5*(-x*np.sin(u+t)+y*np.cos(u+t))
  a1,a2=F(lo),F(hi);assert min(a1,a2)>0.1
  if kind=='lower' and hi-lo>1e-10:m=(a2-a1)/(hi-lo);b=a1-m*lo
  elif kind=='fixed':m=0;b=F(0)
  else:m=df(ctr);b=F(ctr)-m*ctr
  res.append((float(m),float(b)))
 return res
class Model:
 def __init__(self,p,R):
  self.p=p=align(p);self.n=n=len(p);self.R=R;self.L=length(p)
  self.ij=cKDTree(p[:,:2]).query_pairs(2**.5*(1+2*R)+1e-7,output_type='ndarray');self.U,_=separating_axes(p,*self.ij.T);self.phi=np.arctan2(self.U[:,1],self.U[:,0]);self.g=((p[self.ij[:,0],:2]-p[self.ij[:,1],:2])*self.U).sum(1)
 def lp(self,ranges,kind,ctr=None):
  p,n,R,L=self.p,self.n,self.R,self.L
  if ctr is None:ctr=np.zeros(n)
  rows=[];cols=[];vals=[];rhs=[];owners=[]
  def add(coeff,b,i,j):
   nr=len(rhs);rhs.append(b);owners.append((i,j))
   for k,v in coeff:
    if v!=0:rows.append(nr);cols.append(k);vals.append(v)
  def C(i,phi):return components(p[i,2],phi,*ranges[i],kind,ctr[i])
  for (i,j),u,phi,d in zip(self.ij,self.U,self.phi,self.g):
   xy=[(3*i,-u[0]),(3*i+1,-u[1]),(3*j,u[0]),(3*j+1,u[1])]
   for (ma,ba),(mb,bb) in itertools.product(C(i,phi),C(j,phi)):add(xy+[(3*i+2,ma),(3*j+2,mb)],d-ba-bb,i,j)
  for i in range(n):
   for m,b in C(i,0.):
    for k in range(2):
     add([(3*i+k,-1),(3*i+2,m)],p[i,k]-b,i,-1)
     add([(3*i+k,1),(3*i+2,m),(3*n,-1)],L-p[i,k]-b,i,-1)
  A=coo_matrix((vals,(rows,cols)),shape=(len(rhs),3*n+1)).tocsr()
  bounds=[[(-R,R),(-R,R),tuple(ranges[i])] for i in range(n)];bound=[z for t in bounds for z in t]+[(-.5,1.35)];bv=np.array(rhs)
  # Uniformly weaken the necessary screen very slightly. Safe constructive bytes still go through metric validation.
  if kind=='lower':bv=bv+2e-10
  opt=linprog(np.r_[np.zeros(3*n),1.],A_ub=A,b_ub=bv,bounds=bound,method='highs',options={'primal_feasibility_tolerance':1e-9,'dual_feasibility_tolerance':1e-9})
  if not opt.success:return None,None,None,dict(success=False,msg=opt.message)
  x=opt.x;q=p.copy()+x[:-1].reshape(n,3)
  # Approximate dual objective independently using 1D variable boxes as the Lagrangian infimum.
  # Any nonnegative multipliers give a bound for this floating-coefficient LP, no dual stationarity assumed.
  lam=np.maximum(-opt.ineqlin.marginals,0.);c=np.r_[np.zeros(3*n),1.]+(A.T@lam);boundsnp=np.array(bound);ll=-bv@lam+np.minimum(c*boundsnp[:,0],c*boundsnp[:,1]).sum();ll-=3e-10
  stress=np.zeros(n)
  for (i,j),s in zip(owners,lam):stress[i]+=s;stress[j if j>=0 else i]+=s if j>=0 else 0
  return L+x[-1],q,stress,dict(success=True,num_constraints=len(rhs),min_side=L+x[-1],dual_weak_bound=L+ll,weighted_rows=int(np.sum(lam>1e-10)),max_lp_residual=float(max(0,(A@x-bv).max())))
def validated(p):
 z=align(p);z[:,:2]*=1+3e-8;bb=serialize(z);ck=verify(bb,len(p));return (max(DD(t['side']) for t in ck.values()) if all(t['reason']=='ok' for t in ck.values()) else None),bb,ck
def do_case(p,angle,R,target,out,tag,limit):
 m=Model(p,R);n=m.n;ab=np.deg2rad(angle);rr=np.tile([-ab,ab],(n,1));ranges0=rr*0;fixed=m.lp(ranges0,'fixed');lo=m.lp(rr,'lower');up=m.lp(rr,'upper');rec=dict(n=n,source=m.L,strict_goal=target,center_radius=R,bearing_radius_degrees=angle,matched_fixed=fixed[-1],relaxed=lo[-1],safe_tangent=up[-1],cutline_pairs=len(m.ij));best=None;tests=[]
 def do_actual(q,app,id):
  nonlocal best
  if q is None:return
  # Snap to the proposed *actual* bearing vector, re-solve every center with exact-support constants, then verify as a full-count packing.
  da=q[:,2]-m.p[:,2];val,pose,_,meta=m.lp(np.c_[da,da],'upper',da)
  if pose is None:return
  s,bb,ck=validated(pose);tests.append(dict(source=app,id=id,fixed_angle_lp=val,v20=None if s is None else str(s),changed_2deg=int((abs(da)>.0349066).sum())))
  if s is not None and (best is None or s<best[0]):best=(s,bb,ck,app,id)
 for tagg,fs in [('fixed',fixed),('safe',up),('relax',lo)]:do_actual(fs[1],tagg,0)
 # Budgeted branch-and-bound on angle intervals: revisit open boxes only; one tile per split, chosen by width^2 times sensitivity.
 todo=[(lo[0],0,rr,lo[1],lo[2])];leaf=[];serial=1;explored=0
 while todo and explored<limit:
  todo.sort(key=lambda t:(t[0],t[1]),reverse=True);lower,k,a,q,stress=todo.pop()
  if lower>target+3e-9:leaf.append(lower);continue
  wid=np.diff(a).ravel();i=np.argmax(wid**2*(1e-9+stress));mid=np.mean(a[i]);explored+=1
  for side in [0,1]:
   z=a.copy();z[i,1-side]=mid;ll,pp,ss,rc=m.lp(z,'lower')
   if rc['success']:
    if ll<=target+3e-9:
     todo.append((ll,serial,z,pp,ss))
     # Try one exact-geometry candidate for each new depth from the two strongest branches.
     if serial<=6:do_actual(pp,'branch_relax',serial)
    else:leaf.append(ll)
   serial+=1
 rec.update(branches_split=explored,remaining_open_boxes=len(todo),closed_boxes=len(leaf),unresolved_best_lower=min([r[0] for r in todo]+leaf,default=None),projections=tests)
 if best:
  s,b,ck,app,i=best;(out/(tag+'.csv')).write_bytes(b);rec.update(verified_best=str(s),v20=ck,sha=hashlib.sha256(b).hexdigest(),winning_mode=app,winning_id=i)
 return rec
def go(src,out):
 out.mkdir(parents=True,exist_ok=True)
 # Positive fixture: four full squares occupying neighboring orthogonal frame pockets, initially 12 degrees; compare independently movable bearings to fixed.
 a=np.deg2rad(12.);p=np.array([(i*1.22,j*1.22,((i+j)%2)*a) for i in range(2) for j in range(2)]);ctl=do_case(p,12.,.7,2.1,out,'control',0)
 assert float(ctl['verified_best'])<ctl['matched_fixed']['min_side']-.03,ctl
 (out/'control.json').write_text(json.dumps(ctl,indent=2))
 x=read(src,[332])[332];v=verify(group(src,332),332);S=float(v['decimal']['side']);stats=do_case(x,8.,.32,S-.00015,out,'n332',8)
 stats['source_v20']=v;stats['source_sha256']=hashlib.sha256(group(src,332)).hexdigest();(out/'result.json').write_text(json.dumps(stats,indent=2));print(json.dumps(stats,indent=2))
if __name__=='__main__':go(*map(Path,sys.argv[1:3]))
