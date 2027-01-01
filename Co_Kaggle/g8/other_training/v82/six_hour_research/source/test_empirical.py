import unittest,numpy as np
from pathlib import Path
class Dummy:pass
G={'np':np,'TransferPolicy':Dummy,'AdaptiveBuildingActor':Dummy}
exec(compile(Path(__file__).with_name('empirical_policy.py').read_text(),'empirical','exec'),G)
class EmpiricalTests(unittest.TestCase):
 def test_feedback_two_step_delay(self):
  k=G['EmpiricalKnowledge'](2,{'training_width':3.,'beta':2.})
  k.begin(10,np.array([297.,297.]));k.enqueue(10,np.array([298.,298.]),np.array([2.,2.]),np.array([.5,.5]),np.array([True,False]));k.begin(11,np.array([298.,298.]));np.testing.assert_equal(k.count,[0,0]);k.begin(12,np.array([297.2,297.2]));np.testing.assert_equal(k.count,[1,0]);self.assertAlmostEqual(k.bias[0],.005);self.assertEqual(k.bias[1],0.)
 def test_gap_clears(self):
  k=G['EmpiricalKnowledge'](1,{});k.begin(2015,np.array([297.]));k.enqueue(2015,np.array([298.]),np.array([2.]),np.array([.5]),np.array([True]));k.begin(0,np.array([297.]));k.begin(1,np.array([297.]));self.assertEqual(k.count[0],1);k.begin(3,np.array([297.]));self.assertEqual(k.count[0],0);self.assertEqual(k.pending,{})
 def test_gains_bounded(self):
  k=G['EmpiricalKnowledge'](1,{});k.count[:]=40;k.begin(0,np.array([297.]));
  for i in range(1,250):
   k.enqueue(i-1,np.array([297.]),np.array([3.]),np.array([1.]),np.array([True]));k.begin(i,np.array([298.]))
  self.assertGreaterEqual(k.scale[0],.65);self.assertLessEqual(k.scale[0],1.35);self.assertLessEqual(k.sigma[0],.6)
if __name__=='__main__':unittest.main()
