from pathlib import Path
import numpy as np,ctypes as C,sys,json,hashlib,time,statistics
from scipy.optimize import minimize,linear_sum_assignment
from scipy.spatial.distance import cdist
from refit import refit
from choose import align
from transfer_patch import serialize,verify
from decimal import Decimal as DD
P=np.pi
def src(n):
 q=np.array([(i,j,.0) for i in range(3) for j in range(2 if n==5 else 3)],float);q=q[:-1] if n==5 else np.r_[q,[[3,1,0]]];q[:,:2]-=.5*(q[:,:2].max(0)+q[:,:2].min(0));q+=np.random.default_rng(4110+n).normal(0,.021,q.shape);return np.r_[q.ravel(),float(np.ptp(q[:,:2],axis=0).max()+1.)]
class Surf:
 def __init__(self,l,n):self.n=n;self.l=l;self.calls=0
 def __call__(self,x):
  self.calls+=1;q=np.ascontiguousarray(x,dtype=float);g=np.zeros_like(q);return self.l.loss(q.ctypes.data,self.n,g.ctypes.data),g
 def H(self,x,h):
  eye=np.eye(len(x))*h;H=np.stack([(self(x+w)[1]-self(x-w)[1])/(2*h) for w in eye],axis=1);return .5*(H+H.T)
def lib(path):
 l=C.CDLL(str((path/'loss.so').resolve()));l.loss.argtypes=[C.c_void_p,C.c_int,C.c_void_p];l.loss.restype=C.c_double;return l
def mini(s,x,cap=200):
 r=minimize(s,x,method='L-BFGS-B',jac=True,options={'maxiter':cap,'maxfun':cap,'ftol':1e-14,'gtol':3e-8,'maxls':16,'maxcor':12});return r.x
def hard(x):
 q=align(x[:-1].reshape(-1,3));v=refit(q,max(4.,x[-1]+3),1.6,clearance=1.5e-7)
 if v is None:return None,None,None
 bs=serialize(v[1]);ck=verify(bs,len(q));sc=max(DD(j['side']) for j in ck.values()) if all(j['reason']=='ok' for j in ck.values()) else None;return sc,bs,ck
def dist(x,y):
 a=x[:-1].reshape(-1,3).copy();b=y[:-1].reshape(-1,3).copy();a[:,:2]-=a[:,:2].mean(0);b[:,:2]-=b[:,:2].mean(0);best=100.
 for refl in (False,True):
  p=a.copy()
  if refl:p[:,0]*=-1;p[:,2]=P-p[:,2]
  for k in range(4):
   if k:p[:,:2]=p[:,[1,0]]*[-1,1];p[:,2]+=P/2
   dd=cdist(p[:,:2],b[:,:2],'sqeuclidean');da=((p[:,2,None]-b[:,2]+P/4)%(P/2)-P/4)**2;M=dd+.15*da;i,j=linear_sum_assignment(M);best=min(best,np.sqrt(np.mean(M[i,j])))
 return best
def misc(s,x):
 r=np.random.default_rng(173);d=r.normal(size=len(x));d/=np.linalg.norm(d);h=1e-6;E,g=s(x);val=(s(x+h*d)[0]-s(x-h*d)[0])/(2*h);return float(abs(val-g@d))
def transition(s,orig,k):
 rng=np.random.default_rng(74870+57*s.n+k);H=s.H(orig,2e-5);eig,v=np.linalg.eigh(H);mode=rng.integers(0,min(7,len(orig)-1));ray=v[:,mode]*(1 if k%2 else -1);z=rng.normal(size=len(orig));z/=np.linalg.norm(z);ray=ray+.38*z;ray/=np.linalg.norm(ray);x=orig+ray*([.24,.42,.68][k%3]);trail=[];zh=None
 for it in range(55):
  E,g=s(x);H=s.H(x,2e-5);lam,U=np.linalg.eigh(H);u=U[:,0];trail.append([float(np.max(abs(g))),float(lam[0]),float(E)])
  if max(abs(g))<2e-7:
   if lam[0]>=-.0009 or lam[1]<2e-5:return None,dict(k=k,why='stationary_wrong_or_ambiguous_index',steps=it+1,final=trail[-1],next=lam[1])
   if dist(x,orig)<.025:return None,dict(k=k,why='same_as_origin',steps=it+1)
   hh=s.H(x,7e-6);e2=np.linalg.eigvalsh(hh);dev=np.linalg.norm(hh-H,ord=2);margin=min(-lam[0],lam[1]);stable=np.max(abs(g))<2e-7 and dev+3e-6<margin and e2[0]<-.0009 and e2[1]>2e-5
   if not stable:return None,dict(k=k,why='unstable_numeric_inertia',steps=it+1)
   return (x,u),dict(k=k,steps=it+1,why='numerically_index_one',infinity_gradient=np.max(abs(g)),lambda_one=lam[0],lambda_two=lam[1],second_step_eigenvalues=e2[:2].tolist(),spectral_hessian_difference=dev,energy=E,barrier_vs_origin=E-s(orig)[0],surrogate=x.tolist())
  # One uphill and remaining downhill directions. The positive denominator is
  # bounded near multiplier zero and step norm capped to avoid uncontrolled jumps.
  d=U.T@g;dirn=-d/np.maximum(np.abs(lam),.008);dirn[0]*=-1
  step=U@dirn;limit=.16 if it<15 else .23;step*=min(1.,limit/(np.linalg.norm(step)+1e-16));x=x+step
 return None,dict(k=k,why='iteration_limit',steps=55,final=trail[-1])
class Spent(Exception):pass
class Limited(Surf):
 def __init__(self,l,n,budget):super().__init__(l,n);self.budget=budget
 def __call__(self,x):
  if self.calls>=self.budget:raise Spent
  return super().__call__(x)
def mncheck(s,x):
 E,g=s(x);H=s.H(x,1e-5);eig=np.linalg.eigvalsh(H);return dict(gradient=float(max(abs(g))),min_eigen=float(eig[0]),energy=float(E),numerical_min=bool(max(abs(g))<8e-6 and eig[0]>-4e-6))
def main(o,n):
 l=lib(o);s=Surf(l,n);raw=src(n);ge=misc(s,raw);assert ge<1e-7;orig=mini(s,raw,600);oc=mncheck(s,orig);# A nearly free interior tile can slow convergence; do not lower the origin stationarity test.
 for _ in range(4):
  if oc['numerical_min']:break
  orig=mini(s,orig,650);oc=mncheck(s,orig)
 ev=s(orig)[0];assert oc['numerical_min'],oc
 os,bs,ck=hard(orig);assert os is not None;(o/f'origin_{n}.csv').write_bytes(bs);meta=dict(surrogate_min=oc,v20=ck,exact=str(os),grad_control=ge);s.calls=0;rows=[];valid=[];best=(os,'origin');ts0=time.perf_counter()
 for k in range(18):
  st,rec=transition(s,orig,k)
  if st is not None:
   x,u=st;ends=[mini(s,x+sg*.055*u,600) for sg in (-1,1)];audit=[mncheck(s,w) for w in ends];span=dist(*ends);distance=[dist(orig,w) for w in ends];sc=[hard(w) for w in ends];accepted=span>.06 and all(t['numerical_min'] for t in audit) and all(t[0] is not None for t in sc) and all(t['energy']<=rec['energy']-1e-7 for t in audit)
   connected=accepted and min(distance)<.045 and max(distance)>.065;rec.update(end_audit=audit,endpoints_RMS=span,origin_distances=distance,anchored_to_origin=bool(connected),separated_legal_minima=bool(accepted),endpoint_v20=[t[2] for t in sc],endpoint_worst_sides=[None if t[0] is None else str(t[0]) for t in sc])
   if accepted:
    valid.append(k)
    for j,(z,B,v) in enumerate(sc):
     (o/f'transition_{n}_{k}_{j}.csv').write_bytes(B)
     if connected and z<best[0]:best=z,f'{k}_{j}';(o/f'best_saddle_{n}.csv').write_bytes(B)
  rows.append(rec)
 cost=s.calls;release=Limited(l,n,cost);rng=np.random.default_rng(56880+n);q=orig.copy();eq=ev;arr=[];br=(os,'origin');nc=0;num=0
 while release.calls<cost:
  k=len(arr);z=np.zeros_like(q);z[:-1]=rng.normal(size=len(q)-1);z/=np.linalg.norm(z);z*=[.24,.42,.68][k%3]
  if k%12==0:q=orig.copy();eq=ev
  try:w=mini(release,q+z,240);e,g=release(w)
  except Spent:break
  score,B,v=hard(w);rngpick=rng.random();acc=e<=eq or rngpick<np.exp(min(0.,(eq-e)/.003));rec=dict(k=k,energy=e,exact=None if score is None else str(score),accepted=bool(acc),gradient=float(max(abs(g))));arr.append(rec)
  if acc:q=w;eq=e
  if score is None:continue
  num+=1
  if score<br[0]:br=score,k;(o/f'best_random_{n}.csv').write_bytes(B);rec['v20']=v
 # Always retain each arm's best, including unmodified physical initial if appropriate.
 for lab,be in [('saddle',best),('random',br)]:
  if be[1]=='origin':(o/f'best_{lab}_{n}.csv').write_bytes((o/f'origin_{n}.csv').read_bytes())
 J=dict(n=n,origin=meta,stationary_trials=rows,random_hops=arr,gradient_calls_saddle=cost,gradient_calls_random=release.calls,legal_random_ends=num,verified_transition_attempts=valid,anchored_attempts=[t['k'] for t in rows if t.get('anchored_to_origin')],best_saddle=[str(best[0]),best[1]],best_random=[str(br[0]),br[1]],seconds=time.perf_counter()-ts0)
 (o/f'run_{n}.json').write_text(json.dumps(J,indent=2));print(n,'origin',os,'grad',cost,'saddles',len([t for t in rows if t['why']=='numerically_index_one']),valid,J['anchored_attempts'],'best',best,br,'hops',len(arr),flush=True)
if __name__=='__main__':main(Path(sys.argv[1]),int(sys.argv[2]))
