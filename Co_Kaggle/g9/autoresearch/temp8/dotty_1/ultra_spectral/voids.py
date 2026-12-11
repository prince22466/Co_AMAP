"""Steer coarse empty-space frequencies using the analytic pinwheel, then remove the prior."""
from pathlib import Path
import argparse,hashlib,math,json
import numpy as np
from scipy.optimize import minimize
from .fourier import Reflect,seed,sat,stats,certify,PIN
from autoresearch.common.geometry import groups,grid_side
from autoresearch.common.score_official import verify

LB=2+2**-.5
PINWHEEL=np.array([(a,b,0.)for a in [.5,LB-.5]for b in [.5,LB-.5]]+[(LB/2,LB/2,np.pi/4)])
def desc(P,n,L,K,beta,amp):
 F=Reflect(n,L,K,beta);base=Reflect(5,LB,K,beta)
 _,b=base.raw(PINWHEEL)
 tar=(L*L-n)/(LB*LB-5)*b*amp
 def objective(q):
  q=q.reshape(-1,3)
  _a,u=F.raw(q);energy=float(np.dot((u-tar)**2,F.w))
  # Shift desired cosine coefficients only. The analytic orientation gradients do
  # not need numerical FFT/PDE differentiation, and the wall penalty stays unchanged.
  a=q[:,2];c=np.cos(a);s=np.sin(a);U=np.stack((c,s),axis=1);V=np.stack((-s,c),axis=1)
  from .fourier import sf
  g=np.zeros_like(q)
  z=(u-tar)*F.w
  for k in (F.k,F.g):
   x=U@k.T*.5;y=V@k.T*.5
   au,du=sf(x);av,dv=sf(y);m=q[:,:2]@k.T
   g[:,:2]+=((-np.sin(m)*au*av)*z)@k
   g[:,2]+=(np.cos(m)*(du*y*av-au*dv*x))@z
  w=.5*(abs(c)+abs(s));lo=np.maximum(0.,w[:,None]-q[:,:2]);hi=np.maximum(0.,q[:,:2]+w[:,None]-L)
  G=np.column_stack((2*(hi-lo),(hi+lo).sum(axis=1)*(-s*np.sign(c)+c*np.sign(s))))
  c0=14/n
  return energy+c0*float(np.sum(lo*lo+hi*hi)),(g+c0*G).ravel()
 return objective
def run(n,L,k):
 p=seed(n,L,k)
 F=[];e=0
 for B,T,amp in [(2,60,1.),(4,95,.80),(7,115,.22),(11,140,0.)]:
  f=desc(p,n,L,B,.5,amp)
  q=minimize(f,p.ravel(),jac=True,method='L-BFGS-B',options=dict(maxiter=T,ftol=3e-15,gtol=1e-9,maxls=40))
  p=q.x.reshape(-1,3);e+=q.nfev
  F.append(dict(band=B,template_fraction=amp,calls=int(q.nfev),**stats(p,L)))
 v,s,c=sat(p,L,650)
 return dict(n=n,L=L,seed=k,arm='void',stages=F,after_sat=stats(v,L),objective_calls=int(e+c),**certify(v))
def main():
 a=argparse.ArgumentParser();a.add_argument('out',type=Path);a.add_argument('--baseline',type=Path,default=Path('submission_13.csv'));z=a.parse_args();d=z.baseline
 assert hashlib.sha256(d.read_bytes()).hexdigest()==PIN;D=dict(groups(d))
 ref=float(verify((17,D[17]))[2])
 out=dict(targets={20:grid_side(20),17:ref},records=[])
 for n,L,r,k0 in [(20,4.999,15,2900),(17,ref-1e-6,9,1800)]:
  for i in range(r):
   g=run(n,L,i+k0);out['records'].append(g);z.out.write_text(json.dumps(out,indent=2));print(n,i,g['side'],flush=True)
if __name__=='__main__':main()
