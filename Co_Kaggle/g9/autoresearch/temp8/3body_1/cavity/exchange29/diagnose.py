"""Only export matched Boolean target edges (not reference coordinate values, bearings, clearances or transforms)."""
from pathlib import Path
import numpy as np
from scipy.optimize import linear_sum_assignment
from scipy.spatial.distance import cdist
from refit import separating_axes
from transfer import read,length
from choose import align
from cavity import half
import sys,json
def graphs(p,tol=.015):
 n=len(p);i,j=np.triu_indices(n,1);u,h=separating_axes(p,i,j);g=((p[i,:2]-p[j,:2])*u).sum(1)-h
 ht=half(p[:,2,None]);L=length(p);wp=np.c_[p[:,:2]-ht,L-p[:,:2]-ht]
 return {(int(a),int(b)) for a,b,gg in zip(i,j,g) if gg<tol}|{(int(a),n+int(b)) for a,b in zip(*np.where(wp<tol))}
def center(p):
 p=align(p);p[:,:2]-=length(p)/2;return p
def diagnose(src,base,out):
 q=center(read(base,[29])[29]);r=center(read(src,[29])[29]);best=None
 for flip in [-1,1]:
  for k in range(4):
   z=r.copy();z[:,0]*=flip;z[:,2]=np.arctan2(np.sin(z[:,2]),flip*np.cos(z[:,2]))
   for _ in range(k):
    z[:,:2]=z[:,[1,0]]*[-1,1];z[:,2]+=np.pi/2
   d=cdist(q[:,:2],z[:,:2]);i,j=linear_sum_assignment(d);rms=np.mean(d[i,j]**2)**.5
   if best is None or rms<best[0]:best=rms,z[j]
 b=graphs(align(q));t=graphs(align(best[1]));diff=dict(add=sorted(t-b),drop=sorted(b-t),common=sorted(t&b));out.write_text(json.dumps(diff));print({k:len(e) for k,e in diff.items()},best[0],diff['add'],diff['drop'])
if __name__=='__main__':diagnose(*map(Path,sys.argv[1:4]))
