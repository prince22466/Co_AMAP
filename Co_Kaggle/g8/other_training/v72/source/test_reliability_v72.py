"""Pure synthetic one-way causal/state and model-output invariants."""
import unittest
import numpy as np
import occupancy_model_v72_filter as F
import occupancy_model_v72_reliability as R
from event_filter import EVENT_ROOM
from spec import ROOM_FEATURES,GLOBAL_FEATURES

def fake_model(width):
 return {'sign':{'mean':np.zeros(width),'std':np.ones(width),'coef':np.zeros((3,width)),'intercept':np.log([.1,.8,.1]),'classes':[0,1,2]},'negative_magnitude':{'constant':.1},'positive_magnitude':{'constant':.1},'weighted_sign_prior':[.1,.8,.1],'negative_base_rate':.1,'positive_base_rate':.1}
def sample(Rn,N):
 x=np.zeros((Rn,len(ROOM_FEATURES)));g=np.zeros(len(GLOBAL_FEATURES));g[list(GLOBAL_FEATURES).index('headcount_gateway')]=N;g[list(GLOBAL_FEATURES).index('clock_hour')]=12;return x,g

def primary():
 x,g=sample(4,5);e,_,_,_,_=F.FilterFeatures().step(x,g,raw_schedule=(True,True));return {'format':F.V72_FILTER_FORMAT,'event_model':fake_model(e.shape[1]),'transition_model':fake_model(17),'future_model':fake_model(17),'likelihood_strength':1.,'admission_score_mode':'conservative_min','admission_threshold':.8,'calibration':{k:{'a':1.,'b':0.} for k in ('vacant_now','vacant_action','vacant_joint')}}

class TestReliability(unittest.TestCase):
 def test_no_native_cap_or_calendar_injection(self):
  m1=F.LearnedStateFilter(primary());m2=F.LearnedStateFilter(primary());r1=R.ReliabilityFeatures();r2=R.ReliabilityFeatures();gi={k:i for i,k in enumerate(GLOBAL_FEATURES)}
  for n in (0,5,5,4,0):
   x,g=sample(4,n);h=g.copy()
   for k in ('inferred_room_cap','hours_until_next_occupancy','headcount_delta','day_steps','observed_peak_people','schedule_now','schedule_soon'):h[gi[k]]=987.
   a,p=r1.step(m1,*m1.features.step(x,g,raw_schedule=(True,True)));b,q=r2.step(m2,*m2.features.step(x,h,raw_schedule=(True,True)));np.testing.assert_equal(p,q);np.testing.assert_equal(a['posterior'],b['posterior']);self.assertAlmostEqual(a['count_now'].sum(),n,9)
 def test_primary_posterior_unchanged(self):
  base=primary();m1=F.LearnedStateFilter(base);m2=F.LearnedStateFilter(base);rf=R.ReliabilityFeatures()
  for n in (0,5,5,4,8):
   x,g=sample(3,n);a=m1.step_prepared(*m1.features.step(x,g,raw_schedule=(True,True)));b,p=rf.step(m2,*m2.features.step(x,g,raw_schedule=(True,True)));self.assertEqual(p.shape,(3,len(R.RELIABILITY_NAMES)));np.testing.assert_equal(a['posterior'],b['posterior']);np.testing.assert_equal(a['p_joint_raw'],b['p_joint_raw'])
 def test_runtime_independent_reliability(self):
  base=primary();w=len(R.RELIABILITY_NAMES);art={'format':R.RELIABILITY_FORMAT,'base_filter':base,'reliability_feature_names':R.RELIABILITY_NAMES,'reliability_model':{'mean':np.zeros(w),'std':np.ones(w),'coef':np.zeros((1,w)),'intercept':[5.]},'reliability_calibration':{'a':1.,'b':0.},'admission_threshold':.8};a=R.V72ReliabilityInference(art);b=F.LearnedStateFilter(base)
  for n in (5,4,5):
   x,g=sample(3,n);p=a.step(x,g,raw_schedule=(True,True));q=b.step(x,g,raw_schedule=(True,True));np.testing.assert_equal(p['expected_count_now'],q['expected_count_now']);np.testing.assert_equal(p['p_joint_vacant'],q['p_joint_vacant']);self.assertEqual(int(p['admit_vacant'].sum()),2);self.assertEqual(p['opening_deployment_enabled'],False)
  x,g=sample(3,5);p=a.step(x,g,raw_schedule=None);self.assertFalse(p['supported']);self.assertFalse(p['admit_vacant'].any())
if __name__=='__main__':unittest.main()
