"""Public gateway and pure technical tests of the bidirectional-margin research variant."""
import unittest
import numpy as np
from test_v73_gateway import gateway, V73, PARENT, obs, call, model
class BidirectionalTests(unittest.TestCase):
 def setUp(self):
  self.gw=gateway(V73,'bidir');self.g=self.gw.__enter__();self.fn=self.g[2]._v73_bidir_margin
 def tearDown(self):self.gw.__exit__(None,None,None)
 def inputs(self,**kw):
  a=dict(native_lo=np.array([294.10]),native_hi=np.array([296.90]),resid=np.array([[-1.,1.]]),
   l=294.,h=297.,active=np.array([True]),stable=np.array([True]),measured=np.array([295.]),
   current=np.array([295.]),idle=np.array([293.9]),gain=np.array([.05]),sigma=np.array([.03]),group=np.array([0]))
  a.update(kw);return a
 def test_relief_and_tightening(self):
  a,z,q=self.fn(**self.inputs());np.testing.assert_allclose(a,[294.03]);np.testing.assert_allclose(z,[296.97]);self.assertEqual(q['margin_relief_admitted_rooms'],1)
  a,z,q=self.fn(**self.inputs(resid=np.array([[1.,-1.]])));np.testing.assert_allclose(a,[294.20]);np.testing.assert_allclose(z,[296.80]);self.assertEqual(q['margin_tightening_rooms'],1)
 def test_unsupported_relief_preserves_native(self):
  cases=[{'stable':np.array([False])},{'sigma':np.array([.2])},{'measured':np.array([294.01])},{'current':np.array([297.001])},{'active':np.array([False])}]
  for overrides in cases:
   q=self.inputs(**overrides);a,z,_=self.fn(**q);np.testing.assert_array_equal(a,q['native_lo']);np.testing.assert_array_equal(z,q['native_hi'])
 def test_zero_and_narrow_native_band_preserved(self):
  q=self.inputs(native_lo=np.array([294.005]),native_hi=np.array([296.995]),sigma=np.array([.1]),resid=np.zeros((1,2)))
  a,z,c=self.fn(**q)
  self.assertEqual(a.tobytes(),q['native_lo'].tobytes());self.assertEqual(z.tobytes(),q['native_hi'].tobytes());self.assertEqual(c['margin_relief_admitted_rooms'],0)
  q['resid']=np.array([[-1.,1.]]);a,z,c=self.fn(**q);self.assertEqual(a.tobytes(),q['native_lo'].tobytes());self.assertEqual(z.tobytes(),q['native_hi'].tobytes())
 def test_native_skip_cannot_change(self):
  q=self.inputs(native_lo=np.array([294.05]),idle=np.array([294.04]),sigma=np.array([.02]));a,z,c=self.fn(**q)
  np.testing.assert_array_equal(a,q['native_lo']);np.testing.assert_array_equal(z,q['native_hi']);self.assertEqual(c['margin_demand_skip_veto_ahus'],1)
  q=self.inputs(idle=np.array([294.13]),resid=np.array([[1.,-1.]]));a,z,c=self.fn(**q)
  np.testing.assert_array_equal(a,q['native_lo']);np.testing.assert_array_equal(z,q['native_hi']);self.assertEqual(c['margin_demand_skip_veto_ahus'],1)
 def test_float32_margin_certified_after_cast(self):
  q=self.inputs(native_lo=np.array([294.1],np.float32),native_hi=np.array([296.9],np.float32),sigma=np.array([.031234]))
  a,z,c=self.fn(**q);self.assertGreaterEqual(a[0],294.031234);self.assertLessEqual(z[0],296.968766)
  self.assertEqual(a.dtype,np.float32);self.assertEqual(z.dtype,np.float32)
 def test_gateway_nonzero_research_technical(self):
  w=model.initial_theta(3).copy();w[model.PARAM_SLICES['room_head.b']]=[-1.,1.]
  model.set_controller_weights(self.g[2].TransferPolicy,w,enabled=True)
  different=0
  with gateway(PARENT,'native-bidir') as b:
   for i in range(120):
    x=obs(i,room=296.97,outside=310.,tank=350.)
    a=call(self.g,x.copy(),i==0);z=call(b,x.copy(),i==0)
    different+=int(any(a[k].tobytes()!=z[k].tobytes() for k in a))
  st=self.g[0]._policy.v73_statistics
  print('synthetic signed-relief fixture',st,'changed',different)
  self.assertGreater(st.get('margin_relief_requested_rooms',0),0)
  self.assertGreater(st.get('margin_relief_admitted_rooms',0),0)
  # This is an actual gateway fixture with artificial observations, not the
  # official thermal simulator or a measure of energy/comfort.
  self.assertGreater(different,0)
if __name__=='__main__':unittest.main()
