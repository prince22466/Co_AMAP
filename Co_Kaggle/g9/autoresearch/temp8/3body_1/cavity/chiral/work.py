"""Receive symbolic graph/priors only; fit one genuine n506 vs axial-only matched test."""
from pathlib import Path
import numpy as np,sys,json,ctypes as C,hashlib
from scipy.sparse import coo_matrix
from scipy.sparse.linalg import lsqr
from scipy.optimize import minimize
from scipy.spatial import cKDTree
from fit import add,save
from capture import binang,fold,canon,axial,P
from transfer import length,read
from choose import align
from cavity import half
from refit import refit,separating_axes
from transfer_patch import serialize
from slp import Sym,local
from screen import ctr
def embed(z,S):
 a=fold(np.array(z['bearings']))*P/48;h=half(a);n=len(a);rr=[];cc=[];vv=[];rhs=[]
 def eq(i,j,v,w,d):
  R=len(rhs);rr.extend([R,R]);cc.extend([2*i,2*i+1]);vv.extend(w*v)
  if j is not None:rr.extend([R,R]);cc.extend([2*j,2*j+1]);vv.extend(-w*v)
  rhs.append(w*d)
 for i,j,c,hit in z['edges']:
  ph=c*P/16;u=np.array([np.cos(ph),np.sin(ph)]);v=np.array([-u[1],u[0]]);axes=[a[i],a[i]+P/2,a[j],a[j]+P/2];d=(.5+half(a[i]-a[j]))/max(abs(np.cos(ph-np.array(axes))))
  eq(j,i,u,1 if hit else .25,d if hit else max(d+.105,1.39));eq(j,i,v,1.5 if hit else .8,0.)
 for k,ids in enumerate(z['wall_order']):
  ax=k%2;u=np.eye(2)[ax];t=np.eye(2)[1-ax]
  for rank,i in enumerate(ids):
   eq(i,None,u,3.,h[i] if k<2 else S-h[i]);eq(i,None,t,.12,(rank+.5)*S/len(ids))
 A=coo_matrix((vv,(rr,cc)),shape=(len(rhs),2*n)).tocsr();x=lsqr(A,rhs,atol=2e-11,btol=2e-11)[0].reshape(n,2);return np.c_[x,a]
def base(Z,K):
 n=K['n'];src=K['source'][1];S=K['target']-1;m=(n-src-1)//2;assert n==src+2*m+1
 q=embed(Z[str(src)],S);q[:,1]+=1;bottom=np.c_[(np.arange(m+1)+.5)*(S+1)/(m+1),np.full(m+1,.5),np.zeros(m+1)];right=np.c_[np.full(m,S+.5),(np.arange(m)+.5)*S/m+1,np.zeros(m)];w=np.vstack((q,bottom,right));w[:,:2]-=(S+1)/2;return w
def relations(w,K):
 i,j=cKDTree(w[:,:2]).query_pairs(1.70,output_type='ndarray').T;d=w[j,:2]-w[i,:2];cd=np.rint(np.arctan2(d[:,1],d[:,0])*16/P).astype(int)%32;B=binang(w[:,2]);ak=K['ax_hist']['roles'];ok=K['ob_hist']['roles'];aa=[];oo=[];aW=[];oW=[];hcodes=[]
 for I,J,c in zip(i,j,cd):
  k=axial(B[I],B[J],c);k1=canon(B[I],B[J],c);k2=canon(B[J],B[I],(c+16)%32)
  if k in ak:aa.append((I,J));aW.append(1.5*(ak[k]-.55))
  ps=[(ok[x],x,sg) for x,sg in [(k1,np.sign(fold(B[I]))),(k2,np.sign(fold(B[J])))] if x in ok]
  if ps:
   pr,role,sg=max(ps);oo.append((I,J));oW.append(1.5*(pr-.55));hcodes.append((role,int(sg)))
 return [(np.array(aa).reshape(-1,2),np.array(aW)),(np.array(oo).reshape(-1,2),np.array(oW))],hcodes
def inspect(q,E,M):
 ans=[]
 for ij,wt in E:
  i,j=ij.T;u,h=separating_axes(q,i,j);gg=((q[i,:2]-q[j,:2])*u).sum(1)-h
  ans.append(dict(pairs=len(i),true_tight=int(sum(abs(gg)<1e-5)),near=int(sum(abs(gg)<.01)),involving_frame=int(sum(j>=M)),frame_tight=int(sum((j>=M)&(abs(gg)<1e-5)))))
 return dict(axial=ans[0],oblique=ans[1])
def trueviol(q,L):
 w=ctr(q);i,j=cKDTree(w[:,:2]).query_pairs(1.415,output_type='ndarray').T;u,h=separating_axes(w,i,j);g=((w[i,:2]-w[j,:2])*u).sum(1)-h;wm=abs(w[:,:2])+half(w[:,2,None])-L/2
 return dict(pairs_overlapping_1e_8=int(sum(g< -1e-8)),max_penetration=max(0.,-float(min(g))),wall_components_over_1e_8=int(sum((wm>1e-8).ravel())),max_wall_excess=max(0.,float(wm.max())),true_span=float(length(w)))
def main(o,mode):
 K=json.loads((o/'preflight.json').read_text());Z=json.loads((o/'symbolic.json').read_text());assert K['pass_gate'];H=K['target'];N=K['n'];M=K['source'][1];q=base(Z,K);lib=C.CDLL(str((o/'kernel.so').resolve()));D=C.c_double;I=C.c_int;A=C.c_void_p;lib.loss.argtypes=[I,A,D,I,D,A,A];lib.loss.restype=D;res=[]
 for r in range(2):
  w=q.copy();rng=np.random.default_rng(62506+r)
  if r:w[:,:2]+=rng.normal(0,.026,(N,2));w[:,2]+=rng.normal(0,.009,N)
  st=hashlib.sha256(serialize(w)).hexdigest();E,roles=relations(w,K);i,j=np.vstack([e[0] for e in E[:1+mode]]).T;ww=np.concatenate([e[1] for e in E[:1+mode]])
  tape=[];sym=Sym(q,np.arange(N),False)
  for lam,num in [(.22,230),(.055,240),(0.,520)]:
   def fun(x):
    pp=np.ascontiguousarray(x.reshape(-1,3));grad=np.zeros_like(pp);stats=np.zeros(2);F=lib.loss(len(pp),pp.ctypes.data,H,0,0.,grad.ctypes.data,stats.ctypes.data)
    if lam:
     f,g=add(pp,i,j,ww,lam);F+=f;grad+=g
    return F,grad.ravel()
   sol=minimize(fun,w.ravel(),jac=True,method='L-BFGS-B',options=dict(maxiter=num,maxfun=num,maxls=24,gtol=1e-9,ftol=1e-16,maxcor=10));w=sol.x.reshape(-1,3);tape.append(dict(nfev=sol.nfev,interest=inspect(w,E,M),real= trueviol(w,H)))
  uq=refit(align(w),H+3,1.1,clearance=1.5e-7)
  if uq is None:uq=refit(align(w),H+6,3.,clearance=1.5e-7)
  assert uq is not None;w=ctr(uq[1]);start=save(w,o,f'hard_{mode}_{r}.csv');before=inspect(w,E,M);sch=[.022]*4+[.010]*4+[.004]*4+[.0015]*4+[.00055]*3+[.00018,.00005,.00001];history=[]
  res.append(dict(seed=r,initial_sha=st,role_counts={f'{a}:{b}':roles.count((a,b)) for a,b in sorted(set(roles))},stages=tape,hard=start,hard_contact=before,trust_steps=sch));(o/f'arm_{mode}.json').write_text(json.dumps(res,indent=2,sort_keys=True))
def polish(o,mode):
 K=json.loads((o/'preflight.json').read_text());Z=json.loads((o/'symbolic.json').read_text());N=K['n'];M=K['source'][1];H=K['target'];res=json.loads((o/f'arm_{mode}.json').read_text());q=base(Z,K);sym=Sym(q,np.arange(N),False)
 for rec in res:
  r=rec['seed'];w=q.copy();rng=np.random.default_rng(62506+r)
  if r:w[:,:2]+=rng.normal(0,.026,(N,2));w[:,2]+=rng.normal(0,.009,N)
  E,roles=relations(w,K);w=ctr(read(o/f'hard_{mode}_{r}.csv',[N])[N]);hist=[]
  for t in rec['trust_steps']:
   q1=local(ctr(w),sym,t);L=length(q1) if q1 is not None else None
   if L is not None and L<length(w)-2e-10:w=q1
   hist.append(None if L is None else float(L))
  finish=save(w,o,f'final_{mode}_{r}.csv');end=inspect(w,E,M);rec.update(finish=finish,final_contact=end,strict_box_after_fit=trueviol(w,H),trust_results=hist);print(mode,r,finish['v20']['decimal']['side'],end,flush=True)
 (o/f'arm_{mode}.json').write_text(json.dumps(res,indent=2,sort_keys=True))
if __name__=='__main__':
 if len(sys.argv)>3:polish(Path(sys.argv[1]),int(sys.argv[2]))
 else:main(Path(sys.argv[1]),int(sys.argv[2]))
