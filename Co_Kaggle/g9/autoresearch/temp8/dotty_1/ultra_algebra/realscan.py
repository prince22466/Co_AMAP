"""Global fixed-signed-graph search at one pinned size, with replayable exact adaptive dual panels."""
import argparse,hashlib,math,json,itertools as it
from fractions import Fraction as F
from pathlib import Path
import numpy as np
from scipy.optimize import linprog
from scipy.sparse import coo_array,hstack,csc_array
from .eliminate import System,Fraction_positive,poly,bern,val,normal,support,evaluate,PIN
from autoresearch.common.geometry import groups
from autoresearch.common.score_official import verify
def bern_free(a,l,u):
 d=u-l;n=len(a)-1
 m=[sum(a[k]*math.comb(k,j)*l**(k-j)*d**j for k in range(j,n+1)) for j in range(n+1)]
 return [sum(F(math.comb(i,j),math.comb(n,j))*m[j] for j in range(i+1)) for i in range(n+1)]
class Fast(System):
 def compile(self):
  r=[];c=[];v=[];bs=[];G=[]
  for k,(A,b,g,_) in enumerate(self.R):
   for j,q in A.items():
    if any(q):
     r.append(k);c.append(j);v.append([float(x) for x in q])
   bs.append([float(x) for x in b]);G.append(g)
  self.idx=(np.asarray(r,np.int32),np.asarray(c,np.int32));self.coef=np.asarray(v);self.rhs=np.asarray(bs);self.guard=np.asarray(G)
  self.slack=csc_array(-np.ones((len(self.R),1)))
  self.memo={}
 def oracle(self,t,guard=False):
  if not guard and t in self.memo:return self.memo[t]
  z=float(t)**np.arange(5);k=(1+float(t)**2)**2
  A=coo_array((self.coef@z/k,self.idx),shape=(len(self.R),2*self.n)).tocsc()
  b=self.rhs@z/k-(1e-8*self.guard if guard else 0)
  if guard:
   obj=np.zeros(2*self.n);bounds=[(-float(self.r),float(self.r))]*(2*self.n)
  else:
   A=hstack((A,self.slack),format='csc');obj=np.r_[np.zeros(2*self.n),1.]
   bounds=[(-float(self.r),float(self.r))]*(2*self.n)+[(None,None)]
  r=linprog(obj,A_ub=A,b_ub=b,bounds=bounds, method='highs',options={'primal_feasibility_tolerance':1e-9,'dual_feasibility_tolerance':1e-9})
  if not r.success:return None
  if guard:
   x=r.x.reshape(-1,2)+float(self.L/2)
   a=np.array(self.pal)*2*math.atan(float(t))
   return np.column_stack((x,a))
  self.memo[t]=float(r.fun),[(i,Fraction_positive(-x))for i,x in enumerate(r.ineqlin.marginals) if x<-1e-10]
  return self.memo[t]

def affine_cert(G,la,ra,l,u):
 # Nonnegative rational multipliers on every angle point by exact interpolation of endpoint duals.
 lv=dict(la);rv=dict(ra);q={};rhs=[F(0)]*6
 def acc(poly_,vec,lam0,lam1):
  for j,v in enumerate(vec):
   poly_[j]+=lam0*v
   poly_[j+1]+=lam1*v
 for k in set(lv)|set(rv):
  x=lv.get(k,F(0));y=rv.get(k,F(0));b=(y-x)/(u-l);a=x-b*l
  A,Z,_,_=G.R[k]
  acc(rhs,Z,a,b)
  for j,c in A.items():acc(q.setdefault(j,[F(0)]*6),c,a,b)
 err=F(0);count=[0,0]
 for z in q.values():
  if not any(z):continue
  t=bern_free(z,l,u);lo,hi=min(t),max(t)
  if lo>=0 or hi<=0:
   v=G.r*(1 if lo>=0 else -1);rhs=[u+v*w for u,w in zip(rhs,z)];count[0]+=1
  else:err+=G.r*max(-lo,hi);count[1]+=1
 return max(bern_free(rhs,l,u))+err,rhs,err,count
def continuous(G,start,end,budget=650,include_affine=True):
 work=[(start,end)];certs=[];un=[];found=[];n=0;lp_fail=0
 while work and n<budget:
  l,u=work.pop(0);md=(l+u)/2;n+=1
  z=G.oracle(md)
  if z is None:un.append([str(l),str(u),'LP failed']);lp_fail+=1;continue
  v,w=z
  if v>0:
   ub,q,sl,k,ns,unk=G.certify(w,l,u)
   if ub<0:
    certs.append(dict(lo=str(l),hi=str(u),upper=str(ub),polynomial=list(map(str,q)),abs_error=str(sl),
       mode='constant',multiplier=[[i,str(x)]for i,x in w],sign_stable=ns,sign_unknown=unk))
    continue
  else:
   p=G.oracle(md,True)
   if p is not None:
    V=evaluate(p)
    if V['side'] and V['side']<=float(G.L)+1e-8:found.append(dict(t=str(md),angle_deg=math.degrees(2*math.atan(float(md))),**V));break
  if include_affine and u-l>F(1,10**9):
   t,y=G.oracle(l),G.oracle(u)
   if t and y and min(t[0],y[0])>0:
    ub,q,sl,count=affine_cert(G,t[1],y[1],l,u)
    if ub<0:
     certs.append(dict(lo=str(l),hi=str(u),upper=str(ub),polynomial=list(map(str,q)),abs_error=str(sl),
       mode='affine',left_mult=[[i,str(x)]for i,x in t[1]],right_mult=[[i,str(x)]for i,x in y[1]],sign_stable=count[0],sign_unknown=count[1]))
     continue
  if u-l<=F(1,10**10):un.append([str(l),str(u),'width cap']);continue
  work.extend([(l,md),(md,u)])
 missing=un+[[str(l),str(u),'budget']for l,u in work]
 return dict(processed=n,certified=certs,found=found,unresolved=missing,total_area_covered=str(sum(F(p['hi'])-F(p['lo'])for p in certs)),arc=[str(start),str(end)],lp_calls=len(G.memo))
def make_branch(rows,L,choice=0,relax_ties=False):
 Q=np.array(rows,float);d=np.array([math.remainder(a,math.pi/2) for a in Q[:,2]])
 palette=[0 if abs(v)<1e-4 else 1 if v>0 else -1 for v in d]
 ctr=float(np.median(abs(d[np.abs(d)>1e-4])))
 G=Fast(palette,L);G.ignored=[];n=len(Q)
 for i in range(n):G.wall(i,(F(0),F(0)),(G.L,G.L))
 for i,j in it.combinations(range(n),2):
  dd=Q[j,:2]-Q[i,:2];dirs=np.array([d[k]+r*np.pi/2 for k in [i,j] for r in range(4)])
  v=np.cos(dirs)*dd[0]+np.sin(dirs)*dd[1];m=max(v)
  opts=np.flatnonzero(v>=m-1e-8)
  k=int(opts[0] if choice==0 or len(opts)==1 else opts[-1])
  if relax_ties:
   normals=np.column_stack((np.cos(dirs),np.sin(dirs)))
   h=.5*(1+abs(math.cos(d[i]-d[j]))+abs(math.sin(d[i]-d[j])))
   alt=[o for o in range(8)if v[o]>=m-1e-6 and np.linalg.norm(normals[k]-normals[o])>.025]
   if alt and m-h<1e-6:
    G.ignored.append([i,j]);continue
  G.pair(i,j,k%4,i if k<4 else j)
 G.compile()
 return G,ctr
def main():
 a=argparse.ArgumentParser();a.add_argument('out',type=Path);a.add_argument('--baseline',type=Path,default=Path('submission_13.csv'));a.add_argument('--nodes',type=int,default=620);a.add_argument('--n',type=int,default=88);a.add_argument('--relax-ties',action='store_true');z=a.parse_args();d=z.baseline
 assert hashlib.sha256(d.read_bytes()).hexdigest()==PIN;D=dict(groups(d));n=z.n
 ref=verify((n,D[n]));L=F(ref[2])-F(1,100000)
 G,t=make_branch(D[n],L)
 # Feasibility sanity check slightly loose at the historical angle, before strict global exploration.
 loose,t=make_branch(D[n],F(ref[2])+F(1,1000000))
 at=F(str(math.tan(t/2)));a=loose.oracle(at,True)
 positive=evaluate(a) if a is not None else None
 out=dict(n=n,reference=ref[2],target=str(L),baseline_sha256=PIN,theta_reference_deg=math.degrees(t),ordered_palette=G.pal,rows=len(G.R),historical_angle_relaxed_control=positive)
 records=[]
 for branch in [0]:
  sys,_=make_branch(D[n],L,branch,z.relax_ties)
  S=continuous(sys,F(0),F('.41421357'),z.nodes);records.append(dict(branch=branch,relax_ties=z.relax_ties,dropped_pairs=sys.ignored,**S))
  print(n,branch,S['processed'],len(S['certified']),len(S['unresolved']),len(S['found']),S['total_area_covered'],flush=True)
  out['records']=records;z.out.write_text(json.dumps(out,indent=2))
if __name__=='__main__':main()
