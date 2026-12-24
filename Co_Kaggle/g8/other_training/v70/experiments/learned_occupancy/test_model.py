import itertools, unittest
import numpy as np
from occupancy_model import CausalFeatures,condition_counts,CountEstimator
class TestModel(unittest.TestCase):
 def test_dp_exact_bruteforce(self):
  p=np.array([[.2,.3,.5],[.6,.3,.1],[.3,.5,.2]])
  for total in range(7):
   exact=np.zeros_like(p);z=0.
   for state in itertools.product(range(3),repeat=3):
    if sum(state)!=total:continue
    q=np.prod([p[i,k] for i,k in enumerate(state)]);z+=q
    for i,k in enumerate(state):exact[i,k]+=q
   np.testing.assert_allclose(condition_counts(p,total),exact/z,atol=1e-10)
 def test_aggregate_extremes_and_unsupported(self):
  p=np.tile([.999999,.0000005,.0000005],(100,1));q=condition_counts(p,190.)
  self.assertAlmostEqual(float(np.sum(q@np.arange(3))),190.,places=7)
  self.assertIsNone(condition_counts(p,3.2));self.assertIsNone(condition_counts(p,201));self.assertIsNone(condition_counts(p,np.nan))
 def test_causal_prefix_and_reset(self):
  a=CausalFeatures(['measured_K','innovation_kW'],['headcount_gateway','clock_hour'])
  b=CausalFeatures(a.room_features,a.global_features)
  seq=[]
  for t in range(8):
   x=np.array([[294.,t],[295.,-t]]);g=np.array([3.,t/12]);m=np.ones_like(x,bool);gm=np.ones_like(g,bool)
   seq.append(a.one(x,m,g,gm)[0])
   if t<5:np.testing.assert_equal(seq[-1],b.one(x,m,g,gm)[0])
  np.testing.assert_equal(a.one(x,m,g,gm,reset=True)[0],b.one(x,m,g,gm,reset=True)[0])
 def test_posterior_reversible(self):
  net={'classes':[0,1],'mean':[0.],'scale':[1.],'weights':[[[1.]]],'biases':[[0.]]}
  art={'network':net,'temperature':1.,'transition_mix':.4,'transition':np.tile([[.9,.1],[.1,.9]],(3,1,1)).tolist()}
  f=CountEstimator(art);x=np.array([[-5.],[5.]])
  q,ok=f.step(x,0);self.assertTrue(ok);self.assertTrue((q[:,0]==1).all())
  q,ok=f.step(x,1);self.assertTrue(ok);self.assertGreater(q[1,1],q[0,1]);self.assertAlmostEqual(q[:,1].sum(),1.)
  q,ok=f.step(x,2);self.assertTrue(ok);self.assertTrue((q[:,1]==1).all())
if __name__=='__main__':unittest.main()
