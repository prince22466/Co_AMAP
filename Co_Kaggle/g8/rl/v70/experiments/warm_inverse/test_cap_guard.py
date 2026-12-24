"""Prospective saturation stress, shared deterministic fixtures for frozen equal2 and equal3."""
from test_inverse import execute,init
import numpy as np
def stress(name):
 rg=np.random.default_rng(1403);cl=execute(name);changes=fail=0;worst=0.
 for i in range(512):
  a,u,out,cur,l,lo,hi,c,d=init(cl,rg,i);base=c.copy();orig=a.src
  tx=a.dispatch(u,out,cur,cur*0,l,lo,hi,c,d);w=rg.uniform(.6,1.6,len(cur))
  if np.array_equal(c,base):continue
  changes+=1;rr,r0=(1+np.array((float(c[1]),float(base[1]))))*.5
  a0=orig[0]*w;a1=tx[0]*w
  # Matched across variants. Lower than the actor's online estimate to force real saturation.
  cap=.6*a0.sum();v0=a0*min(1.,cap/a0.sum())*(1.-r0);v1=a1*min(1.,cap/a1.sum())*(1.-rr)
  ratio=float(np.min(v1/v0))
  if ratio<1.-1.e-6: fail+=1;worst=max(1.-ratio,worst)
 return dict(fixtures=512,accepted_changes=changes,shortfall_cases=fail,worst_fractional_shortfall=worst)
if __name__=='__main__':
 import json
 a,b=stress('equal2'),stress('equal3');print(json.dumps(dict(equal2=a,equal3=b),indent=2))
 assert a['shortfall_cases']>0 and b['shortfall_cases']==0 and b['accepted_changes']>0
