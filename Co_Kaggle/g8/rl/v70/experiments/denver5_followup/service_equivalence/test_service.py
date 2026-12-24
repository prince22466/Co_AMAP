import math,unittest
from pathlib import Path
import numpy as np
scope={'np':np};exec(Path(__file__).with_name('service.py').read_text(),scope)
match=scope['_service_match'];reheat=scope['_service_reheat'];step=scope['_service_slew'];rate=scope['_service_supported_rate']
class Tests(unittest.TestCase):
 def test_lag_and_endpoints(self):
  self.assertEqual(step(348.5,310.,2.5,.5),348.);self.assertEqual(step(348.5,350.,2.5,.5),350.);self.assertEqual(step(310.,350.,2.5,.5),312.5)
 def test_measured_rate_support(self):
  self.assertIsNone(rate([.5,.5]));self.assertEqual(rate([.5,.5,.5]),.5);self.assertIsNone(rate([.5,.5,2.5]));self.assertIsNone(rate([.5,.5,np.nan]))
 def test_uncapped_and_capped(self):
  f=np.array([.1,.4,1.]);a=np.array([.6,.1,.4]);s=np.array([277.,285.,290.]);n,q=match(f,a,s,315.,348.5,.561,308.15);np.testing.assert_allclose(q,reheat(n,a,s,348.5,.561,308.15));self.assertTrue(np.all(n<f));self.assertTrue(np.all(q<=a*(308.15-s)))
 def test_no_heat_no_flow(self):
  f=np.zeros(2);n,q=match(f,np.ones(2),np.array([285.,290.]),315.,350.,.561,308.15);np.testing.assert_array_equal(n,f);np.testing.assert_array_equal(q,f)
 def test_no_change_when_same_tank(self):
  f=np.array([.2,.7]);n,q=match(f,np.ones(2),np.array([282.,285.]),350.,350.,.561,308.15);np.testing.assert_allclose(n,f)
 def test_fail_cooler_or_nonpositive_gap(self):
  f=np.array([.2]);a=np.array([.6]);s=np.array([287.]);self.assertIsNone(match(f,a,s,345.,320.,.561,308.15));self.assertIsNone(match(f,a,np.array([315.]),315.,350.,.561,308.15))
 def test_fail_invalid(self):
  self.assertIsNone(match(np.array([np.nan]),np.ones(1),np.array([280.]),315.,350.,.561,308.15));self.assertIsNone(match(np.array([.2]),np.array([-.1]),np.array([280.]),315.,350.,.561,308.15))
 def test_valve_global_normalization(self):
  f=np.array([0.,.031,.54,.2]);a=np.ones(4);s=np.linspace(280.,295.,4);n,q=match(f,a,s,320.,350.,.561,308.15);peak=max(.001,n.max());pressure=np.float32(2*peak**2-1);valves=np.asarray(2*n/peak-1,dtype=np.float32);eff=np.sqrt((float(pressure)+1)/2)*(valves.astype(float)+1)/2;np.testing.assert_allclose(reheat(eff,a,s,350.,.561,308.15),q,atol=2e-6)
if __name__=='__main__':unittest.main()
