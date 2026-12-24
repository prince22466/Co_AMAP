"""Pure deployment tests: no private simulator imports/labels."""
import unittest
from types import SimpleNamespace
import numpy as np
from features import capture_predict_inputs,finish_prediction,previous_commands,features_from_actor
class TestCapture(unittest.TestCase):
 def test_predict_before_pipeline_shift(self):
  r=SimpleNamespace(gain=np.array([.2,.3]),observed=(np.array([12.,13.]),np.array([.5,.4])),pending=(np.array([20.,21.]),np.array([.7,.8])))
  p=capture_predict_inputs(r,True)
  r.pending[0][:]=999.;r.observed[1][:]=999.
  z=np.array([296.,297.]);u=np.array([295.,294.]);finish_prediction(p,(z,u),2)
  z[:]=0;u[:]=0
  np.testing.assert_array_equal(p['obs_intercept'],[12.,13.]);np.testing.assert_array_equal(p['obs_air'],[.5,.4])
  np.testing.assert_array_equal(p['pending_intercept'],[20.,21.]);np.testing.assert_array_equal(p['pending_air'],[.7,.8])
  np.testing.assert_array_equal(p['cur'],[296.,297.]);np.testing.assert_array_equal(p['idle'],[295.,294.])
  self.assertTrue(p['skip'])
 def test_previous_actions(self):
  b=SimpleNamespace(ahus=[dict(zones=[dict(damper=5,valve=6),dict(damper=7,valve=8)],run=0,supply=0,pressure=1,recirc=2)],water_run=1,water_supply=3,water_pressure=4)
  prev=np.arange(9,dtype=float);new=-np.arange(9,dtype=float)
  h=[(prev,np.array([1,0])),(new,np.array([0,1]))]
  self.assertTrue(np.isnan(previous_commands(b,[],1)).all())
  np.testing.assert_array_equal(previous_commands(b,h,1)[0],[-5.,-7.])
  np.testing.assert_array_equal(previous_commands(b,h,2)[0],[5.,7.])
  np.testing.assert_array_equal(previous_commands(b,h,1)[6],[1.,1.])
  np.testing.assert_array_equal(previous_commands(b,h,2)[6],[0.,0.])
if __name__=='__main__':unittest.main()
