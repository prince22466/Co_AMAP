import time,numpy as np,json
from scipy.optimize import linprog
from test_mincost import make
from mincost import network_ssap
rows=[];rng=np.random.default_rng(42)
# Warm up JIT outside timings.
A,u,v,upper,bounds,tail,tail2,tail3,nodes,c,bal=make(3,3,2,42);network_ssap(u,v,upper,c,bal,nodes)
for n,K in [(30,40),(79,20),(79,50),(79,100),(79,120),(100,160)]:
 A,u,v,upper,bounds,tail,tail2,tail3,nodes,c,bal=make(n,K,2,42)
 # First ramp then partial departure and reopening; modest aggregate changes.
 peak=min(n*2,K);N=np.maximum(1,np.rint(np.r_[np.linspace(1,peak,K//2),np.linspace(peak,peak/4,K-K//2)]).astype(int))
 bal[:]=0;bal[-1]=-N[-1];bal[np.arange(K)*(2*n+1)+n]=np.diff(np.r_[0,N])
 t=time.perf_counter();ok,x,p,it=network_ssap(u,v,upper,c,bal,nodes);speed=time.perf_counter()-t
 for method in ('highs','highs-ipm'):
  t=time.perf_counter();lp=linprog(c,A_eq=A,b_eq=bal,bounds=bounds,method=method,options={'time_limit':10.});old=time.perf_counter()-t
  tc=lambda z:z[tail]+z[tail2]+z[tail3]
  rows.append(dict(n=n,K=K,ssap_ms=speed*1000,lp_ms=old*1000,lp_method=method,iterations=int(it),ok=bool(ok and lp.success),same_final_counts=int(np.sum(tc(x)==tc(lp.x))) if lp.success else None,objective_delta=float(c@x-lp.fun) if lp.success else None))
print(json.dumps(rows,indent=2));open('mincost_realistic.json','w').write(json.dumps(rows,indent=2))
