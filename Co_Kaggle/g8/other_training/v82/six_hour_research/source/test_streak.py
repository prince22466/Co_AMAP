import unittest, numpy as np
from streak_release import next_streak
class TestStreak(unittest.TestCase):
 def test_contiguous(self):
  p=np.array([.03,.15,.07]);prev=np.array([2,5,0])
  self.assertTrue(np.array_equal(next_streak(p,prev,True,.1),[3,0,1]))
 def test_reset(self):
  self.assertTrue(np.array_equal(next_streak([.03,.15],[30,40],False,.1),[1,0]))
 def test_invalid(self):self.assertIsNone(next_streak([.03,np.nan],None,False,.1))
if __name__=='__main__':unittest.main()
