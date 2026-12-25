"""Synthetic guard and strict predeclared FIT-only protocol tests."""
import unittest
from pathlib import Path
import numpy as np
import train_v72_final as D
import occupancy_model_v72_final as G
from occupancy_model_v72_reliability import RELIABILITY_FORMAT,RELIABILITY_NAMES
from test_reliability_v72 import sample,primary

class TestFinal(unittest.TestCase):
 def artifact(self,mode='reliability'):
  W=len(RELIABILITY_NAMES)
  return {'format':RELIABILITY_FORMAT,'base_filter':primary(),'reliability_feature_names':RELIABILITY_NAMES,'reliability_model':{'mean':np.zeros(W),'std':np.ones(W),'coef':np.zeros((1,W)),'intercept':[5.]},'reliability_calibration':{'a':1.,'b':0.},'admission_threshold':.8,'resource_limits':G.FINAL_RESOURCE_LIMITS,'selected_admission':mode}
 def test_no_hard_room_cap_with_valid_workload(self):
  a=G.V72FinalReliabilityInference(self.artifact());X,Y=sample(3,14);p=a.step(X,Y,raw_schedule=(True,True));self.assertTrue(p['supported']);self.assertAlmostEqual(p['expected_count_now'].sum(),14.,8);self.assertEqual(p['resource_diagnostic']['reason'],'supported')
 def test_large_public_total_abstains_before_allocating(self):
  a=G.V72FinalReliabilityInference(self.artifact());X,Y=sample(85,1e8);p=a.step(X,Y,raw_schedule=(True,True));self.assertFalse(p['supported']);self.assertFalse(p['admit_vacant'].any());self.assertEqual(p['resource_diagnostic']['reason'],'numerical_resource_envelope');self.assertIsNone(a.base.prev_total)
  X,Y=sample(85,4);p=a.step(X,Y,raw_schedule=(True,True));self.assertTrue(p['supported']);self.assertAlmostEqual(p['expected_count_now'].sum(),4.,8)
 def test_both_frozen_admission_branches(self):
  a=G.V72FinalReliabilityInference(self.artifact('reliability'));b=G.V72FinalReliabilityInference(self.artifact('primary'));X,Y=sample(3,5);pa=a.step(X,Y,raw_schedule=(True,True));pb=b.step(X,Y,raw_schedule=(True,True));np.testing.assert_equal(pa['expected_count_now'],pb['expected_count_now']);np.testing.assert_equal(pa['p_joint_vacant'],pb['p_joint_vacant']);self.assertEqual(pa['admit_vacant'].sum(),2);self.assertEqual(pb['admit_vacant'].sum(),0)
 def test_zero_net_lag_alignment(self):
  y=np.array([[1.,0.],[0.,1.],[0.,1.],[1.,0.]]);o={'lag_valid':np.array([False,True,True,True]),'lag_count':np.array([[0.,0.],[1.,0.],[0.,1.],[0.,1.]]),'mu':y.copy()};r=D.zero_net_metrics({'now':y},o);self.assertEqual(r['zero_net_transition_ticks'],2);self.assertEqual(r['zero_net_changed_room_ticks'],4);self.assertEqual(r['zero_net_changed_rooms_lag_observed'],2);self.assertEqual(r['zero_net_lagged_revised_previous_count_MAE'],0.)
 def test_fit_cal_scope(self):
  f,c=D.plans(Path('../v72-v73-data/panel-v2/occupancy_manifest.json'),Path('../v72-transfer-data/panel/transfer_fit_view.json'));self.assertEqual(len(f),12);self.assertEqual(len(c),3);self.assertEqual({p['id'] for p in f},set(k for q in D.FOLDS for k in q));self.assertTrue(all(p['split']=='train' for p in f));self.assertTrue(all(p['split']=='calibration' for p in c));self.assertFalse(any(p['id'].startswith('va') for p in f+c))
if __name__=='__main__':unittest.main()
