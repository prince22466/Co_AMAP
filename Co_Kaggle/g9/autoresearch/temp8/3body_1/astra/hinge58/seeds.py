import itertools,json,warnings
from collections import Counter
import numpy as np
from scipy.optimize import milp,Bounds,LinearConstraint
from scipy import sparse
warnings.filterwarnings('ignore',message='Unrecognized options detected:')
def seeds():
 # tuples are integer cell offsets for the canonical pivot at (0,0).
 local=np.array([[-1.5,-.5],[-.5,-.5],[-.5,.5],[.5,.5]])
 choices=[];keys=set()
 for length in (4,2):
  for flip in (1,-1):
   for rot in range(4):
    a=rot*np.pi/2; R=np.rint([[np.cos(a),-np.sin(a)],[np.sin(a),np.cos(a)]]).astype(int);D=R@np.diag([1,flip])
    for cx,cy in itertools.product(range(9),repeat=2):
     p=local[:length]@D.T+[cx,cy]; ij=np.floor(p).astype(int);ijset=tuple(sorted(map(tuple,ij)))
     if np.min(ij)<0 or np.max(ij)>7 or ijset in keys:continue
     keys.add(ijset);choices.append([length,cx,cy,rot,flip,ijset])
 ns=len(choices);A=np.zeros((66,ns))
 for j,(k,*_,xy) in enumerate(choices):
  for x,y in xy:A[8*x+y,j]=1 
  A[64+(k==2),j]=1
 A=sparse.csr_matrix(A);out=[]
 for seed in range(6):
  rng=np.random.default_rng(1284+seed)
  r=milp(rng.random(ns),integrality=np.ones(ns),bounds=Bounds(0,1),constraints=LinearConstraint(A,np.r_[np.full(64,-np.inf),14,1],np.r_[np.ones(64),14,1]),options={'threads':1,'time_limit':4,'mip_rel_gap':1.})
  if r.x is None:print(seed,r.message,flush=True);continue
  t=[choices[j][:-1] for j in np.flatnonzero(r.x>.5)];t.sort(key=lambda z:-z[0]);out.append(t);print(seed,len(t),flush=True)
 with open('seeds.json','w') as f:json.dump(out,f)
if __name__=='__main__':seeds()
