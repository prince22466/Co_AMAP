"""Preserve nonaxis labels to distinguish easy grid recovery from a new branch."""
import argparse,hashlib,math,json
from pathlib import Path
import numpy as np
from scipy.optimize import minimize
from ..vacancy_relax import residual
from .fourier import Reflect,seed,sat,stats,certify,PIN
from autoresearch.common.geometry import groups,grid_side
from autoresearch.common.score_official import verify
def anchors(p,L,n):
 # Independent geometric label allocation, not fitted to a packing or tied to final positions.
 k=n-math.floor(L)**2
 targets=L*np.array([[.26,.26],[.74,.74],[.26,.74],[.74,.26]])
 left=set(range(n));G=[];p=p.copy()
 B=[(None,None)]*(3*n)
 for i,g in enumerate(targets[:k]):
  j=min(left,key=lambda j:float(np.linalg.norm(p[j,:2]-g)));left.remove(j);sg=[1,1,-1,-1][i]
  p[j,2]=sg*max(abs(p[j,2]),np.deg2rad(12.))
  a,b=sorted([sg*np.deg2rad(12.),sg*np.pi/4])
  B[3*j+2]=(a,b);G.append(j)
 return p,B,G
def run(n,L,key):
 p,B,G=anchors(seed(n,L,key),L,n);stages=[]
 a=p.copy();q0=0
 for K,N in [(2,60),(4,95),(7,115),(11,140)]:
  F=Reflect(n,L,K)
  z=minimize(F.fun,a.ravel(),jac=True,method='L-BFGS-B',bounds=B,options=dict(maxiter=N,ftol=3e-15,gtol=1e-9,maxls=40))
  a=z.x.reshape(-1,3);q0+=z.nfev;stages.append(dict(band=K,**stats(a,L)))
 def f(X):
  e,g,_=residual(X,L);return e,g
 out=dict(n=n,L=L,seed=key,labels=G,spectral_stages=stages)
 for tag,X,N in [('locked_spectral',a,600),('locked_direct',p,600+q0)]:
  s=minimize(f,X.ravel(),jac=True,method='L-BFGS-B',bounds=B,options=dict(maxiter=N,ftol=1e-18,gtol=1e-10,maxls=40))
  y=s.x.reshape(-1,3);seen=certify(y);relaxed,e,z=sat(y,L,360);done=certify(relaxed)
  out[tag]=dict(locked=seen,unlocked=done,constrained_calls=int(s.nfev),released_calls=z,
   held_stats=stats(y,L),released_stats=stats(relaxed,L))
 return out
def main():
 a=argparse.ArgumentParser();a.add_argument('out',type=Path);a.add_argument('--baseline',type=Path,default=Path('submission_13.csv'));z=a.parse_args();d=z.baseline
 assert hashlib.sha256(d.read_bytes()).hexdigest()==PIN;D=dict(groups(d));T={}
 for n in (12,20):T[n]=float(verify((n,D[n]))[2]) if n in D else grid_side(n)
 out=dict(references=T,records=[])
 for n in [20,12]:
  for key in range(10):
   g=run(n,T[n]-.001,key+(2900 if n==20 else 4100));out['records'].append(g);z.out.write_text(json.dumps(out,indent=2))
   print(n,key,[(k,g[k]['locked']['side'],g[k]['unlocked']['side']) for k in ['locked_spectral','locked_direct']],flush=True)
if __name__=='__main__':main()
