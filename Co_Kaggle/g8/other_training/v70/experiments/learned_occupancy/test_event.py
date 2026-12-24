import itertools, unittest
import numpy as np
from event_filter import EventFeatures,_condition_nonnegative_columns,count_transition,LearnedEventFilter
from spec import ROOM_FEATURES,GLOBAL_FEATURES
class TestEvent(unittest.TestCase):
 def test_impossible_zeros(self):
  p=np.array([[.5,0,.5],[1.,0,0.]])
  self.assertIsNone(_condition_nonnegative_columns(p,1))
  np.testing.assert_equal(_condition_nonnegative_columns(p,2),[[0.,0.,1.],[1.,0.,0.]])
 def test_swap_possible_at_unchanged_total(self):
  prior=np.array([[0.,1.],[1.,0.]])
  A=np.tile(np.array([[.9,.1],[.1,.9]]),(3,1,1))
  # First room strong departure, second strong arrival: total unchanged.
  like=np.array([[1.,.001,.001],[.001,.001,1.]])
  z=count_transition(prior,1,1,A,like)
  self.assertAlmostEqual(float(z[:,1].sum()),1.)
  self.assertGreater(z[1,1],.9)
 def test_aggregate_arrival_and_departure(self):
  p=np.tile([1.,0.,0.],(3,1));A=np.tile(np.full((3,3),1/3.),(3,1,1))
  q=count_transition(p,0,2,A);self.assertAlmostEqual(float((q@np.arange(3)).sum()),2.)
  q=count_transition(q,2,0,A);np.testing.assert_equal(q[:,0],np.ones(3))
 def test_causal_event_feature_shape(self):
  f=EventFeatures(ROOM_FEATURES,GLOBAL_FEATURES);X=np.ones((3,len(ROOM_FEATURES)));G=np.zeros(len(GLOBAL_FEATURES))
  a,s=f.one(X,np.ones_like(X,bool),G,np.ones_like(G,bool));self.assertTrue(s.all())
  X[0,ROOM_FEATURES.index('innovation_centered_kW')]=np.nan
  b,s=f.one(X,np.isfinite(X),G,np.ones_like(G,bool));self.assertEqual(a.shape,b.shape);self.assertFalse(s[0])
if __name__=='__main__':unittest.main()
