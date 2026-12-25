"""Pure variable-support filter invariants and fictional swap evidence."""
import unittest,numpy as np
import occupancy_model_v72_filter as F
from event_filter import _condition_nonnegative_columns
class TestFilter(unittest.TestCase):
 def model(self):
  a={'mean':np.zeros(17),'std':np.ones(17),'coef':np.zeros((3,17)),'intercept':np.log([.2,.6,.2]),'classes':[0,1,2]};return {'sign':a,'negative_magnitude':{'constant':.1},'positive_magnitude':{'constant':.1}}
 def test_dynamic_support_exact_and_zero_net_swap(self):
  p=np.zeros((2,6));p[0,4]=1.;p[1,1]=1.;ctx=np.zeros((2,13));ctx[:,6]=2.5;N=5;prior,ok=F.transition_joint(p,N,N,ctx,self.model());self.assertTrue(ok);self.assertAlmostEqual((prior@np.arange(6)).sum(),5.,8)
  # Strong down/up evidence with unchanged aggregate; never force net-zero
  # aggregate to mean no local changes. Individual count may exceed 3.
  like=np.ones((2,11));like[0,4]=1e4;like[1,6]=1e4;v,ok=F.transition_joint(p,N,N,ctx,self.model(),like);self.assertTrue(ok);self.assertAlmostEqual((v@np.arange(6)).sum(),5.,8);self.assertLess((v@np.arange(6))[0],(prior@np.arange(6))[0]);self.assertGreater((v@np.arange(6))[1],(prior@np.arange(6))[1])
 def test_initial_and_large_aggregate(self):
  for R,N in ((1,9),(5,47),(7,0)):
   p=F.initial_dist(R,N);np.testing.assert_allclose(p.sum(1),1.);self.assertAlmostEqual((p@np.arange(N+1)).sum(),N,8)
 def test_fast_condition_reference_parity(self):
  r=np.random.default_rng(4);p=r.random((5,8));p[p<.1]=0.;a=F.fast_condition(p,16);b=_condition_nonnegative_columns(p,16.);np.testing.assert_allclose(a,b,rtol=1e-10,atol=1e-12);self.assertAlmostEqual((a@np.arange(8)).sum(),16.,8)
 def test_future_joint_and_positive_support(self):
  p=F.initial_dist(5,16);ctx=np.zeros((5,13));ctx[:,6]=3.2;a,m,j=F.future_summary(p,ctx,self.model());self.assertTrue(np.all(j<=a+1e-12));self.assertTrue(np.all(j<=p[:,0]+1e-12));self.assertTrue(np.all(m>=0));self.assertTrue(np.all((a>=0)&(a<=1)))
 def test_context_independent_native_cap(self):
  from spec import ROOM_FEATURES,GLOBAL_FEATURES
  R=5;X=np.zeros((R,43),float);G=np.zeros(18,float);g={k:i for i,k in enumerate(GLOBAL_FEATURES)};G[g['headcount_gateway']]=22;G[g['clock_hour']]=14;G[g['weekday']]=2;H=G.copy()
  for k in ('inferred_room_cap','hours_until_next_occupancy','headcount_delta','day_steps','observed_peak_people','schedule_now','schedule_soon'):H[g[k]]=999.
  a=F.FilterFeatures();b=F.FilterFeatures();f,s,c,N,o=a.step(X,G,raw_schedule=(True,True));f2,s2,c2,N2,o2=b.step(X,H,raw_schedule=(True,True));self.assertTrue(o and o2);np.testing.assert_equal(f,f2);np.testing.assert_equal(c,c2)
if __name__=='__main__':unittest.main()
