"""Blind reflecting-wall Fourier continuation of an orientation-aware unit-square density."""
from pathlib import Path
import argparse,hashlib,itertools as it,math,json
import numpy as np
from scipy.optimize import minimize
from scipy.stats import qmc
from ..vacancy_relax import residual,repair_uniform,repair_fixed_axis
from ..ultra_transfer.experiment import routes
from ..ultra_transfer.score import polish
from autoresearch.common.geometry import groups,grid_side
from autoresearch.common.score_official import verify
PIN='ecadd035ce47f529b11fcf64a8e96d741617e8d397a5e2d62da9e6faf6680616'

def sf(x):
 y=np.sinc(x/np.pi)
 g=np.divide(np.cos(x)-y,x,out=np.zeros_like(x),where=abs(x)>3e-4)
 g=np.where(abs(x)<=3e-4,-x/3+x**3/30-x**5/840,g)
 return y,g
class Reflect:
 def __init__(self,n,L,K,beta=.5):
  self.n=n;self.L=L
  m=np.array([q for q in it.product(range(K+1),repeat=2) if q!=(0,0)])
  self.w=((1+(m[:,0]>0).astype(float))*(1+(m[:,1]>0).astype(float)))*np.exp(-beta*((m/K)**2).sum(axis=1))/n**2
  self.k=m*np.pi/L;self.g=self.k*np.array([1.,-1.]);self.K=K
 def raw(self,P,grad=False):
  theta=P[:,2];c=np.cos(theta);s=np.sin(theta)
  U=np.column_stack((c,s));V=np.column_stack((-s,c))
  r=[];dd=[]
  for k in (self.k,self.g):
   x=U@k.T*.5;y=V@k.T*.5;au,du=sf(x);av,dv=sf(y);m=P[:,:2]@k.T
   a=au*av;C=np.cos(m);r.append((C*a).sum(axis=0))
   if grad:dd.append((-np.sin(m)*a,C*(du*y*av-au*dv*x),k))
  mu=.5*(r[0]+r[1]);out=float(np.dot(self.w,mu*mu))
  if not grad:return out,mu
  mu=self.w*mu
  z=np.zeros_like(P)
  for X,A,k in dd:
   z[:,:2]+=(X*mu)@k
   z[:,2]+=A@mu
  return out,z
 def fun(self,X):
  P=X.reshape(-1,3)
  a=P[:,2];c,s=np.cos(a),np.sin(a);w=(abs(c)+abs(s))*.5
  lo=np.maximum(0.,w[:,None]-P[:,:2]);hi=np.maximum(0.,P[:,:2]+w[:,None]-self.L)
  z=np.column_stack((2*(hi-lo),(hi+lo).sum(axis=1)*(-s*np.sign(c)+c*np.sign(s))))
  energy,gg=self.raw(P,True);factor=14/self.n
  return energy+factor*float(np.sum(lo*lo+hi*hi)),(gg+factor*z).ravel()
def control():
 p=np.array([(i+.5,j+.5,0.)for i,j in it.product(range(3),repeat=2)])
 e,m=Reflect(9,3,14).raw(p);assert np.max(abs(m))<2e-13,(e,max(abs(m)))
 n=7;r=np.random.default_rng(433);P=r.uniform(-.17,2.9,(n,3));f=Reflect(n,2.7,7)
 q=P.ravel();z,g=f.fun(q);b=np.eye(q.size)*1e-6
 gt=np.array([(f.fun(q+u)[0]-f.fun(q-u)[0])/2e-6 for u in b])
 err=float(max(abs(g-gt)));assert err<4e-6,err
 # Positive analytical calibration does not seed any search.
 L=2+2**-.5+1e-7
 P=np.array([(a,b,0.)for a in [.5+1e-9,L-.5-1e-9]for b in [.5+1e-9,L-.5-1e-9]]+[(L/2,L/2,np.pi/4)])
 S=routes([tuple(repr(float(t)) for t in s)for s in P]);assert all(S)
 return dict(exact_grid_cancellation=float(np.max(abs(m))),max_gradient_error=err,analytic_n5_routes=S,analytic_n5=P.tolist())
def seed(n,L,key):
 s=qmc.Sobol(d=3,scramble=True,seed=key)
 x=s.random_base2(math.ceil(math.log2(n)))[:n]
 x[:,2]=np.pi/2*(x[:,2]-.5);x[:,:2]=.53+(L-1.06)*x[:,:2]
 return x
def sat(p,L,T):
 def f(q):
    e,g,_=residual(q,L);return e,g
 s=minimize(f,p.ravel(),jac=True,method='L-BFGS-B',options=dict(maxiter=T,ftol=1e-18,gtol=1e-10,maxls=40))
 return s.x.reshape(-1,3),float(s.fun),int(s.nfev)
def stats(p,L):
 E,G,peak=residual(p.ravel(),L)
 f=abs((p[:,2]+np.pi/4)%(np.pi/2)-np.pi/4)
 return dict(soft=float(E),max_pen=float(peak),mean_bearing_deg=float(np.mean(f)*180/np.pi),below_one_deg=int(np.count_nonzero(f<np.pi/180)),peak_mode=float(max(abs(Reflect(len(p),L,4).raw(p)[1]))))
def certify(p):
 raw=[tuple(repr(float(y))for y in q)for q in p];v=routes(raw)
 out=[]
 side,h=polish(p)
 if h is not None:
    val=routes(h)
    if all(val):out.append((max(map(float,val)),val,h,'all_pair_signed_LP'))
 w,S=repair_uniform(p)
 if S is not None:
    rw=[tuple(repr(float(t))for t in x)for x in w];a=routes(rw)
    if all(a):out.append((max(map(float,a)),a,rw,'uniform'))
 if all(v):out.append((max(map(float,v)),v,raw,'raw'))
 if not out:return dict(side=None)
 s,ss,r,m=min(out,key=lambda a:a[0])
 return dict(side=s,routes=ss,witness=r,repair=m)
def run(n,L,key,final_iters=650):
 z=seed(n,L,key);a=z.copy();hist=[];initial=stats(z,L)
 total=0
 for K,N in [(2,60),(4,95),(7,115),(11,140)]:
  F=Reflect(n,L,K)
  p=minimize(F.fun,a.ravel(),jac=True,method='L-BFGS-B',options=dict(maxiter=N,ftol=3e-15,gtol=1e-9,maxls=40))
  a=p.x.reshape(-1,3);total+=int(p.nfev)
  hist.append(dict(band=K,energy=float(p.fun),calls=int(p.nfev),**stats(a,L)))
 spectral,loss,post=sat(a,L,final_iters)
 # Count-matched evaluation cap for the direct arm (actual may stop earlier).
 direct,loss0,neval=sat(z,L,total+post)
 A=dict(before_hard_fit=stats(a,L),after_hard_fit=stats(spectral,L),prefix_stages=hist,objective_calls=total+post,**certify(spectral))
 B=dict(after_hard_fit=stats(direct,L),objective_calls=neval,**certify(direct))
 return dict(n=n,L=L,seed=key,initial=initial,spectral=A,direct=B)
def main():
 ap=argparse.ArgumentParser();ap.add_argument('out',type=Path);ap.add_argument('--baseline',type=Path,default=Path('submission_13.csv'));ap.add_argument('--small',type=int,default=16);ap.add_argument('--medium',type=int,default=12);ap.add_argument('--target',type=int,default=15);a=ap.parse_args()
 assert hashlib.sha256(a.baseline.read_bytes()).hexdigest()==PIN;D=dict(groups(a.baseline));C=control()
 refs={n:float(verify((n,D[n]))[2]) if n in D else grid_side(n) for n in (5,10,20)}
 out=dict(control=C,references=refs,records=[])
 for n,L,r,k0 in [(5,2.708,a.small,900),(10,3.709,a.medium,1900),(20,4.999,a.target,2900)]:
  for j in range(r):
   g=run(n,L,j+k0);out['records'].append(g);a.out.write_text(json.dumps(out,indent=2))
   print(n,j,g['spectral']['side'],g['direct']['side'],flush=True)
if __name__=='__main__':main()
