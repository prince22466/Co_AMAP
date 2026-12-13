from pathlib import Path
import numpy as np,sys,json,ctypes as C,hashlib
from scipy.sparse import coo_matrix
from scipy.sparse.linalg import lsqr
from scipy.optimize import minimize
from scipy.spatial import cKDTree
from export import key,anglebin,P
from transfer import length
from cavity import half
from choose import align
from refit import refit,separating_axes
from transfer_patch import serialize,verify
def save(p,o,nm):
 bb=serialize(p);ck=verify(bb,len(p));assert all(t['reason']=='ok' for t in ck.values()),ck;(o/nm).write_bytes(bb);return dict(file=nm,sha256=hashlib.sha256(bb).hexdigest(),v20=ck)
def scores(A,B):
 # Both lower groups must support the relation; smoothed independent frequency samples. No hidden target labels.
 return {k:[(a[1]+1)/(a[0]+2),(B[k][1]+1)/(B[k][0]+2)] for k,a in A.items() if k in B and min(a[0],B[k][0])>=5}
def embed(z):
 n=z['n'];m=int(np.sqrt(n));S=m+.5;a=np.array(z['bearing_bins'])*P/24;a=(a+P/4)%(P/2)-P/4;h=half(a);E=np.array(z['edges']);i,j,c,t=E.T
 # Select lattice diagonal vs edge only by symbolic octant; contact graph embeds using a unit-material prior.
 # No measured length, displacement or individual contact angle is exported.
 rr=[];cc=[];vv=[];xy=[]
 def eq(i,j,v,w,target):
  r=len(xy);rr.extend([r,r]);cc.extend([2*i,2*i+1]);vv.extend((w*v).tolist())
  if j is not None:rr.extend([r,r]);cc.extend([2*j,2*j+1]);vv.extend((-w*v).tolist())
  xy.append(w*target)
 for k in range(len(i)):
  I,J=int(i[k]),int(j[k]);u=np.array([np.cos(c[k]*P/4),np.sin(c[k]*P/4)]);v=np.array([-u[1],u[0]])
  # Physical support along 8-way nominal direction, not measured source offsets.
  d=half(a[I]-c[k]*P/4)+half(a[J]-c[k]*P/4)
  eq(J,I,u,1. if t[k] else .38,d if t[k] else max(d,1.45));eq(J,I,v,.64 if t[k] else .35,0.)
 for k,ids in enumerate(z['wall_order']):
  ax=k%2;v=np.eye(2)[ax];w=np.eye(2)[1-ax]
  for rank,I in enumerate(ids):
   eq(I,None,v,2.4,h[I] if k<2 else S-h[I]);eq(I,None,w,.45,(rank+.5)*S/len(ids))
 A=coo_matrix((vv,(rr,cc)),shape=(len(xy),2*n)).tocsr();v=lsqr(A,xy,atol=2e-11,btol=2e-11)[0].reshape(n,2)
 return np.c_[v,a]
def base(z):
 core=embed(z);m=22;s=m+.5
 # Entirely new coordinates, canonical full wall strings; no n530 or lower-stored poses on this path.
 bottom=np.c_[(np.arange(m+1)+.5)*(s+1)/(m+1),np.full(m+1,.5),np.zeros(m+1)]
 right=np.c_[np.full(m,s+.5),(np.arange(m)+.5)*s/m+1,np.zeros(m)]
 core[:,1]+=1;w=np.vstack((core,bottom,right));w[:,:2]-=(s+1)/2;return w
def relations(w,probs):
 ne=cKDTree(w[:,:2]).query_pairs(1.7,output_type='ndarray');i,j=ne.T;delta=w[j,:2]-w[i,:2];C8=np.rint(np.arctan2(delta[:,1],delta[:,0])*4/P).astype(int)%8;b=anglebin(w[:,2]);wts=np.zeros(len(i));un=[]
 for k,(I,J,c) in enumerate(zip(i,j,C8)):
  vals=probs.get(key(b[I],b[J],c),[0,0]);vals1=probs.get(key(b[J],b[I],(c+4)%8),[0,0]);m=min(*vals,*vals1)
  if m>=.64:wts[k]=(m-.55)*1.5
 mask=wts>0;return i[mask],j[mask],wts[mask]
def add(q,i,j,wt,lam):
 a=q[i,2];b=q[j,2];d=q[i,:2]-q[j,:2];T=np.stack([a,a+P/2,b,b+P/2],axis=1);U=np.stack([np.cos(T),np.sin(T)],axis=2);v=np.einsum('ic,ikc->ik',d,U);gp=abs(v)-half(a[:,None]-T)-half(b[:,None]-T);f=gp.argmax(1);k=np.arange(len(i));gap=gp[k,f];u=U[k,f];sg=np.sign(v[k,f]);dr=sg[:,None]*u;own=np.where(f<2,i,j);other=np.where(f<2,j,i);dph=q[other,2]-T[k,f];x=np.cos(dph);y=np.sin(dph);der=.5*(-np.where(abs(x)<1e-10,0,np.sign(x))*y+np.where(abs(y)<1e-10,0,np.sign(y))*x)
 # Only attract separated tiles. Coupled SAT already penalizes real overlaps.
 g=np.maximum(0,gap);dist=np.minimum(g,.18);coef=2*lam*wt*dist;grad=np.zeros_like(q);np.add.at(grad[:,:2],i,coef[:,None]*dr);np.add.at(grad[:,:2],j,-coef[:,None]*dr)
 np.add.at(grad[:,2],own,coef*(sg*(-d[:,0]*u[:,1]+d[:,1]*u[:,0])+der));np.add.at(grad[:,2],other,-coef*der)
 return lam*np.sum(wt*(dist*dist+2*dist*np.maximum(0,g-.18))),grad
def run(o,mode):
 z=json.loads((o/'symbolic.json').read_text());start=base(z['485']);probs=scores(z['442']['contact_histogram'],z['485']['contact_histogram']);lib=C.CDLL(str((o/'loss.so').resolve()));D=C.c_double;I=C.c_int;A=C.c_void_p;lib.loss.argtypes=[I,A,D,I,D,A,A];lib.loss.restype=D
 H=23.5251;out=[];hash0=hashlib.sha256(serialize(start)).hexdigest()
 for r in range(2):
  w=start.copy();rng=np.random.default_rng(90530+r)
  if r:w[:,:2]+=rng.normal(0,.045,(len(w),2));w[:,2]+=rng.normal(0,.013,len(w))
  seed_sha=hashlib.sha256(serialize(w)).hexdigest();ii,jj,ww=relations(w,probs);tape=[];stages=[(.25*mode,190),(.065*mode,180),(0.,260)]
  for lam,num in stages:
   def fun(x):
    pp=np.ascontiguousarray(x.reshape(-1,3));grad=np.zeros_like(pp);stats=np.zeros(2);F=lib.loss(len(pp),pp.ctypes.data,H,0,0.,grad.ctypes.data,stats.ctypes.data)
    if lam:
     f,g=add(pp,ii,jj,ww,lam);F+=f;grad+=g
    return F,grad.ravel()
   sol=minimize(fun,w.ravel(),jac=True,method='L-BFGS-B',options=dict(maxiter=num,maxfun=num,maxls=24,gtol=1e-9,ftol=1e-16,maxcor=10));w=sol.x.reshape(-1,3)
   u,h=separating_axes(w,ii,jj);gg=np.sum((w[ii,:2]-w[jj,:2])*u,axis=1)-h;tape.append(dict(nfev=sol.nfev,contacts_in_prior=int((abs(gg)<.01).sum()),loss=float(sol.fun)))
  # Every pair meeting the start center search radius is constrained, full physical squares.
  q=refit(align(w),H+3,1.1,clearance=1.5e-7)
  if q is None:q=refit(align(w),H+6,3,clearance=1.5e-7)
  rec=dict(seed=r,initial_sha=seed_sha,prior_edges=len(ii),shared_role_types=len(probs),new_frame_prior=int((jj>=485).sum()),stages=tape)
  if q is not None:rec['end']=save(q[1],o,f'final_{mode}_{r}.csv')
  out.append(rec);(o/f'arm_{mode}.json').write_text(json.dumps(out,indent=2));print(mode,r,rec.get('end',{}).get('v20',{}).get('decimal'),flush=True)
if __name__=='__main__':run(Path(sys.argv[1]),int(sys.argv[2]))
