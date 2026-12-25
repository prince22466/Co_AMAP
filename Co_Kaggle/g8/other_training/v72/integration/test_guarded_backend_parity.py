"""Parity of the final embedded V72 production backend and exact external artifact,
on fictional causal input sequences only; no fit or acceptance outcome access.
"""
from pathlib import Path
import hashlib,json,os,sys,unittest
import numpy as np
from test_gateway_fixture import gateway
from spec import ROOM_FEATURES,GLOBAL_FEATURES
EVAL=Path(os.environ['V72_MODEL_SOURCE_DIR'])
MODEL=Path(os.environ['V72_MODEL_ARTIFACT'])
sys.path.insert(0,str(EVAL))
from occupancy_model_v72_final_guarded import V72FinalReliabilityInference
from occupancy_model_v72_final import V72FinalReliabilityInference as OriginalRuntime
from occupancy_model_v72 import v72_valid_total
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()

def frame(t,R=5,N=3,*,missing=False):
 x=np.zeros((R,len(ROOM_FEATURES)),np.float32);g=np.zeros(len(GLOBAL_FEATURES),np.float32)
 i={k:j for j,k in enumerate(ROOM_FEATURES)};k={k:j for j,k in enumerate(GLOBAL_FEATURES)}
 x[:,i['measured_K']]=295.+.025*np.sin(t+np.arange(R));x[:,i['delta_measured_K']]=.025*np.cos(t+np.arange(R))
 x[:,i['innovation_kW']]=.05*np.sin(.7*t+np.arange(R));x[:,i['innovation_centered_kW']]=x[:,i['innovation_kW']]-np.median(x[:,i['innovation_kW']])
 x[:,i['stable']]=1.;x[:,i['gain_K_per_kW']]=.12;x[:,i['thermal_memory']]=.85;x[:,i['prediction_sigma_K']]=.11;x[:,i['current_pred_K']]=x[:,i['measured_K']]
 x[:,i['idle_pred_K']]=x[:,i['measured_K']]+.08;x[:,i['outdoor_K']]=294.+.05*t;x[:,i['area_cells']]=np.arange(R)+30.
 x[:,i['observed_net_kW']]=np.arange(R)*.02;x[:,i['pending_net_kW']]=np.arange(R)*.02+.03
 x[:,i['ahu_area_fraction']]=1./R
 g[k['headcount_gateway']]=N;g[k['headcount_raw']]=N;g[k['clock_hour']]=9.+t/12.;g[k['weekday']]=2.;g[k['measured_tank_K']]=340.+.05*t
 g[k['num_rooms']]=R;g[k['prior_action_count']]=2.;g[k['comfort_low_K']]=294.;g[k['comfort_high_K']]=297.
 if missing:x[0,i['innovation_centered_kW']]=np.nan
 return x,g
class FrozenModelTest(unittest.TestCase):
 def test_embedded_exact_reference_probability_count_resource_parity(self):
  artifact=json.loads(MODEL.read_text());self.assertEqual(sha(MODEL),'22c4b3e989f5c241383fc8adc2d956dbd6c487bc50e29d707c64f649dd082938')
  self.assertFalse(artifact['calibration_admission_summary']['positive_coverage_calibration_gate'])
  direct=V72FinalReliabilityInference(artifact)
  original=OriginalRuntime(artifact)
  with gateway('exact_final_parity') as w:
   emb=w[2].V72_ARTIFACT;self.assertEqual(emb['source_model_sha256'],sha(MODEL));self.assertEqual(emb['resource_limits'],artifact['resource_limits']);self.assertEqual(emb['admission_threshold'],artifact['admission_threshold']);self.assertEqual(emb['selected_admission'],artifact['selected_admission'])
   model=w[2].V72Backend(emb)
   have_supported=False;have_guard=False
   for t,N in enumerate([0,2,3,3,3,2,4,0,6,6,1,10000,2,2.5,2,0]):
    X,G=frame(t,N=N,missing=(t==4));raw=(True,True)
    p=direct.step(X,G,X_valid=np.isfinite(X),G_valid=np.isfinite(G),raw_schedule=raw);q=model.step(X,G,raw_schedule=raw)
    for k in ('supported','opening_applicable','opening_deployment_enabled','resource_diagnostic','p_building_occupied_action','p_opening_within_30m'):
     if isinstance(p[k],float):self.assertAlmostEqual(p[k],q[k],places=13)
     else:self.assertEqual(p[k],q[k],k)
    for k in ('admit_vacant','p_vacant_now','p_vacant_action','p_joint_vacant','expected_count_now','expected_count_action','admission_score','p_vacant_now_count_distribution'):
     np.testing.assert_array_equal(p[k],q[k],err_msg=k)
    if p['supported']:
     have_supported=True;self.assertAlmostEqual(float(np.sum(p['expected_count_now'])),N,places=7)
    if t<11:
     old=original.step(X,G,X_valid=np.isfinite(X),G_valid=np.isfinite(G),raw_schedule=raw)
     self.assertEqual(p['supported'],old['supported'])
     for k in ('admit_vacant','p_vacant_now','p_vacant_action','p_joint_vacant','expected_count_now','expected_count_action','admission_score','p_vacant_now_count_distribution'):
      np.testing.assert_array_equal(p[k],old[k],err_msg='normal-shape correction changed '+k)
    if N==10000:
     self.assertFalse(p['supported']);self.assertFalse(q['admit_vacant'].any());self.assertEqual(p['resource_diagnostic']['reason'],'numerical_resource_envelope');have_guard=True
     self.assertIsNone(direct.base.prev_total);self.assertIsNone(direct.base.features.R);self.assertIsNone(direct.rf.R)
     self.assertIsNone(model.model.base.prev_total);self.assertIsNone(model.model.base.features.R);self.assertIsNone(model.model.rf.R)
    if t==12:
     fresh=V72FinalReliabilityInference(artifact).step(X,G,X_valid=np.isfinite(X),G_valid=np.isfinite(G),raw_schedule=raw)
     np.testing.assert_array_equal(p['expected_count_now'],fresh['expected_count_now'])
     np.testing.assert_array_equal(p['admission_score'],fresh['admission_score'])
   direct.reset();model.reset()
   X,G=frame(0,N=10000)
   p=direct.step(X,G,raw_schedule=(True,True));q=model.step(X,G,raw_schedule=(True,True))
   self.assertFalse(p['supported']);self.assertFalse(q['supported'])
   self.assertEqual(q['resource_diagnostic']['reason'],'numerical_resource_envelope')
   self.assertIsNone(model.model.base.prev_total)
   self.assertTrue(have_supported and have_guard)
if __name__=='__main__':unittest.main()
