"""Pure synthetic model/gradient/feature tests; no acceptance or simulator."""
import unittest,numpy as np
import occupancy_model_v72 as M
import train_occupancy_v72 as T
from spec import ROOM_FEATURES,GLOBAL_FEATURES
class TestV72(unittest.TestCase):
 def inputs(self,N=21,R=5):
  X=np.zeros((R,43),np.float32);G=np.zeros(18,np.float32);r={k:i for i,k in enumerate(ROOM_FEATURES)};g={k:i for i,k in enumerate(GLOBAL_FEATURES)}
  for k in ('measured_K','current_pred_K','idle_pred_K'):X[:,r[k]]=295.
  for k,v in [('gain_K_per_kW',.45),('prediction_sigma_K',.05),('outdoor_K',288.)]:X[:,r[k]]=v
  for k,v in [('headcount_gateway',N),('clock_hour',14),('weekday',1),('measured_tank_K',335),('comfort_low_K',294),('comfort_high_K',297),('num_rooms',R)]:G[g[k]]=v
  return X,G,g
 def test_independent_native_cap_and_heuristics(self):
  X,G,i=self.inputs();H=G.copy()
  for k in ('inferred_room_cap','hours_until_next_occupancy','headcount_raw','prior_action_count','thermal_steps','observed_peak_people','headcount_delta','day_steps','schedule_now','schedule_soon'):H[i[k]]=99.
  a=M.V72FeatureBuilder();b=M.V72FeatureBuilder();f,s,N=a.one(X,G,raw_schedule=(True,True));g,t,Q=b.one(X,H,raw_schedule=(True,True));self.assertTrue(s and t);np.testing.assert_equal(f,g);self.assertEqual(f.shape,(5,485));self.assertEqual(N,Q)
 def test_dynamic_count_support_and_physical_reserve(self):
  p,mu,pi,tau=M.v72_dm_current(np.array([2.,-1.,.5,0.,1.]),0.,77.);self.assertAlmostEqual(mu.sum(),77.,9);self.assertTrue((mu>3).any());self.assertTrue(np.all((p>=0)&(p<=1)))
  p,mu,pi,tau=M.v72_dm_current(np.zeros(5),0.,0.);np.testing.assert_equal(p,np.ones(5));np.testing.assert_equal(mu,np.zeros(5));self.assertEqual(M.v72_admission(np.ones(5),77.,.9).sum(),4)
 def test_unsupported_conservative(self):
  X,G,i=self.inputs();b=M.V72FeatureBuilder();f,ok,_=b.one(X,G,raw_schedule=None);self.assertFalse(ok);G[i['headcount_gateway']]=2.5;self.assertFalse(b.one(X,G,raw_schedule=(1,1))[1])
 def test_dm_gradient_finite_difference(self):
  z=np.array([[.2,-.1,.8],[-.2,.3,.1]],float);g=np.array([.2,-.4]);y=np.array([[7.,0.,2.],[0.,0.,0.]]);N=y.sum(1);l,dz,dg=T.grad_dm(z,g,y,N);eps=1e-5
  for i in np.ndindex(z.shape):
   x=z.copy();x[i]+=eps;a=T.grad_dm(x,g,y,N)[0];x[i]-=2*eps;b=T.grad_dm(x,g,y,N)[0];self.assertAlmostEqual(dz[i],(a-b)/(2*eps),5)
  for i in range(len(g)):
   x=g.copy();x[i]+=eps;a=T.grad_dm(z,x,y,N)[0];x[i]-=2*eps;b=T.grad_dm(z,x,y,N)[0];self.assertAlmostEqual(dg[i],(a-b)/(2*eps),5)
 def test_neural_gradient_updates_and_output(self):
  rng=np.random.default_rng(44);P={k:rng.normal(0,.05,s).astype(np.float32) for k,s in [('W1',(485,48)),('b1',(48,)),('W2',(48,24)),('b2',(24,)),('Wr',(24,5)),('br',(5,)),('Wg',(24,3)),('bg',(3,))]};X=rng.normal(size=(4,3,485)).astype(np.float32);n=np.array([[0,0,0],[4,0,1],[9,1,0],[0,2,0]],float);a=np.array([[1,0,0],[4,1,0],[9,0,0],[0,2,3]],float);N=n.sum(1);op=np.array([1.,0,0,0]);mask=N==0;w=np.ones((5,2));l,_,g=T.loss_grad(P,X,n,a,N,op,mask,w);self.assertEqual(set(g),set(P));self.assertTrue(all(np.isfinite(v).all() for v in g.values()));opt=T.Adam(P);opt.step(P,g,.001);l2,_,_=T.loss_grad(P,X,n,a,N,op,mask,w);self.assertLess(l2,l)
  c={k:{'a':1.,'b':0.} for k in M.V72_CALIBRATION_HEADS};art=dict(format=M.V72_FORMAT,feature_width=485,params={k:v.tolist() for k,v in P.items()},mean=np.zeros(485),std=np.ones(485),calibration=c,admission_threshold=.9);inf=M.V72Inference(art);xx,gg,_=self.inputs(N=63,R=5);out=inf.step(xx,gg,raw_schedule=(1,1));self.assertTrue(out['supported']);self.assertAlmostEqual(out['expected_count_now'].sum(),63.,8);self.assertFalse(out['opening_deployment_enabled']);self.assertFalse(inf.step(xx,gg,raw_schedule=None)['admit_vacant'].any())
if __name__=='__main__':unittest.main()
