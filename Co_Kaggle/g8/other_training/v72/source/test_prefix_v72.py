"""Synthetic classification scope, abstention and matched-coverage tests.
No manifest read, simulator imports or actual heldout evaluation.
"""
import unittest,numpy as np
import paired_prefix_eval_v72 as P
class TestPrefix(unittest.TestCase):
 def test_reward_capture_retains_callable_after_scalar_update(self):
  original=lambda x:(x,x+1);buf=[];capture=P.reward_capture(original,buf)
  for i in range(3):
   reward_value=float(i);self.assertEqual(capture(i),(i,i+1));self.assertEqual(buf.pop(),(i,i+1));self.assertEqual(reward_value,float(i))
 def fixture(self):
  y=np.array([[1.,0.],[0.,1.],[0.,1.],[1.,0.]]);a=np.array([[0.,1.],[1.,0.],[1.,0.],[1.,0.]]);x={'count_now':y,'count_action':a,'service':np.array([True,True,False,True]),'raw_schedule':np.array([[True,True],[True,True],[False,False],[True,True]]),'model_supported':np.array([True,False,True,True]),'room_supported':np.array([[True,True],[False,False],[True,False],[True,True]]),'native_counts':y.copy(),'admit':np.zeros_like(y,bool),'projected':np.zeros_like(y,bool),'applied':np.zeros_like(y,bool),'wide_all':np.zeros_like(y,bool)}
  for k in ('p_vacant_now','p_vacant_action','p_joint_vacant','admission_score'):x[k]=np.full(y.shape,.5)
  x['expected_count_now']=y.copy();x['expected_count_action']=a.copy();return x
 def test_zero_calls_no_precision_and_explicit_abstention(self):
  x=self.fixture();q=P.classification_report(x);p=q['scopes']['positive_aggregate'];self.assertEqual(p['room_ticks'],8);self.assertEqual(p['supported_prediction_room_ticks'],5);self.assertEqual(p['unsupported_prediction_room_ticks'],3);self.assertIsNone(p['native_or_actual_widened_band']['joint']['precision']);self.assertFalse(p['matched_actual_band_ranking_diagnostic']['available_exact_budget']);self.assertEqual(q['zero_net_event_ticks'],2);self.assertEqual(q['zero_net_changed_room_ticks'],4)
 def test_model_only_true_and_false_native_mask_separate(self):
  x=self.fixture();x['projected'][3,1]=True;x['applied'][3,0]=True;x['wide_all'][3,0]=True;x['wide_all'][2,1]=True;q=P.classification_report(x)['scopes']['positive_aggregate'];self.assertEqual(q['projected_learned_vacancy']['joint']['true'],1);self.assertEqual(q['native_or_actual_widened_band']['joint']['false'],1);self.assertEqual(q['all_actual_widened_target_bands']['joint']['false'],2);self.assertTrue(q['matched_actual_band_ranking_diagnostic']['available_exact_budget'])
if __name__=='__main__':unittest.main()
