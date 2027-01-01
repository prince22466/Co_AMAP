import json,time,unittest, numpy as np
from scipy.optimize import linprog
from fast_flow import topology
from mincost import network_ssap
def make(n,K,C,seed):
 rng=np.random.default_rng(seed);state=True
 A,u,v,upper,bounds,tail,tail2,tail3,nodes,sink=topology(n,K,C,state)
 P=rng.dirichlet(np.ones(5),size=(K,n));N=rng.integers(1,n*2+1,K)
 cost=np.zeros((K,10,n));L=np.log(P)
 for i,sign in enumerate((-1,1)):
  p1=L[:,:,2+sign];p2=L[:,:,2+2*sign];c1=L[:,:,2]-p1+2.;c2=p1-p2+2.;avg=(c1+c2)*.5;bad=c2<c1;c1=np.where(bad,avg,c1);c2=np.where(bad,avg,c2);cost[:,1+3*i]=c1;cost[:,2+3*i]=c2;cost[:,3+3*i]=np.maximum(c2+4,4.)
 st=rng.normal(size=(K,n))*.15;cost[:,7]=st;cost[:,8]=np.maximum(st,0.);cost[:,-1]=.15;cost=cost.ravel()
 bal=np.zeros(nodes);bal[sink]=-N[-1];bal[np.arange(K)*(2*n+1)+n]=np.diff(np.r_[0,N])
 return A,u,v,upper,bounds,tail,tail2,tail3,nodes,cost,bal
class TestMincost(unittest.TestCase):
 def test_objective(self):
  result=[]
  for n,K in [(12,5),(30,12),(79,20),(79,50),(79,100)]:
   A,u,v,upper,bounds,tail,tail2,tail3,nodes,c,bal=make(n,K,2,42)
   t=time.perf_counter();ok,x,p,it=network_ssap(u,v,upper,c,bal,nodes);speed=time.perf_counter()-t
   self.assertTrue(ok);np.testing.assert_equal(A@x,bal);self.assertTrue(np.all(x>=0) and np.all(x<=upper))
   reduced=c+p[u]-p[v];self.assertTrue(np.all(reduced[x<upper]>=-1e-6) and np.all(reduced[x>0]<=1e-6))
   t=time.perf_counter();lp=linprog(c,A_eq=A,b_eq=bal,bounds=bounds,method='highs',options={'time_limit':30.});old=time.perf_counter()-t
   self.assertTrue(lp.success);np.testing.assert_allclose(c@x,lp.fun,rtol=1.e-10,atol=1.e-8)
   tailcount=lambda z:z[tail]+z[tail2]+z[tail3]
   result.append(dict(n=n,K=K,ssap_ms=speed*1000,lp_ms=old*1000,iterations=int(it),same_final_counts=int(np.sum(tailcount(x)==tailcount(lp.x))),objective_delta=float(c@x-lp.fun)))
  print(json.dumps(result,indent=2));open('mincost_benchmark.json','w').write(json.dumps(result,indent=2))
if __name__=='__main__':unittest.main()
