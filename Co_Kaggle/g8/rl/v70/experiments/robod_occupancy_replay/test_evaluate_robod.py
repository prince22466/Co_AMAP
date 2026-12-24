"""Pure synthetic fixture tests. No real trace, source labels, or simulator."""
import argparse,json,unittest,sys
from pathlib import Path
import numpy as np
import evaluate_robod as E
class Basics(unittest.TestCase):
 def test_counts_never_clip_ood(self):
  # First room truth exceeds K=3 yet aggregate within 5*3; second tick
  # aggregate outside. Predictions finite and bounded on all raw labels.
  y=np.array([[4.,0,0,0,1.],[16.,0,0,0,0.]])
  q=np.tile(np.array([.25,.25,.25,.25]),(2,5,1))
  agg=E.aggregate_supported(y.sum(1),5,3);support=np.array([True,False]);mask=np.ones(y.shape,bool)
  r=E.count_scores(q,y,support,mask,agg,3)
  self.assertEqual(r['raw_count_gt_K'],2);self.assertEqual(r['raw_gt_K_despite_aggregate_support'],1)
  a=r['all_raw_model_predictions'];self.assertEqual(a['scored_room_ticks'],10)
  self.assertAlmostEqual(a['count_MAE'],float(np.abs(1.5-y).mean()))
  self.assertTrue(a['count_NLL_all_exact_is_infinite']);self.assertIsNone(a['count_NLL_all_exact'])
  self.assertEqual(a['label_support_count_scored'],8);self.assertAlmostEqual(a['vacancy_brier'],float(np.square(.25-(y==0)).mean()))
 def test_nonintegral_and_aggregate_support(self):
  np.testing.assert_equal(E.aggregate_supported(np.array([0,5,15,16,2.5,np.nan,-1.]),5,3),[True,True,True,False,False,False,False])
 def test_zero_proposals_not_precision_success(self):
  y=np.array([[0.,2.]])
  m=np.ones_like(y,bool);q=E.add_rates(E.binary_counts(y,np.zeros_like(m),m));self.assertIsNone(q['vacancy_precision']);self.assertEqual(q['vacancy_recall'],0.)
  k=E.veto_metrics(y,np.zeros_like(m),np.zeros_like(m),np.zeros_like(m),m,m,np.array([True]));self.assertIsNone(k['native_proposal_retention'])
 def test_veto_preserve_unconditioned_and_service_disabled(self):
  y=np.array([[4.,0.],[8.,0.],[0.,0.]])
  prop=np.ones_like(y,bool);service=np.array([True,True,False]);supported=np.array([[True,True],[False,False],[True,True]])
  answer=np.array([[False,True],[False,False],[False,False]]);veto=np.array([[True,False],[False,False],[False,False]])
  z=E.veto_metrics(y,prop,answer,veto,np.ones_like(prop),supported,service)
  self.assertEqual(z['retained_applied_proposals']['called_vacant'],5);self.assertEqual(z['explicit_vetoes'],1);self.assertEqual(z['false_native_proposals_vetoed'],1);self.assertEqual(z['unsupported_native_fallbacks'],2);self.assertEqual(z['not_enabled_outside_service_native_fallbacks'],2)
 def test_event_runs(self):
  y=np.array([[1,0],[1,1],[0,1],[1,0]])
  p=np.ones_like(y,bool);m=np.ones_like(y,bool);r=E.false_runs(y,p,m);self.assertEqual(r['false_runs'],3);self.assertEqual(r['longest_false_run_ticks'],2)
  e=E.event_masks(y);self.assertEqual(sum(E.i(v) for v in e.values()),y.size)

def integration(manifest,prior,hazard):
 # Metadata/model pins plus entirely fictional inputs run each *frozen* model.
 # No actual episode or external room count dataset touched.
 _,models,hm=E.validate_inputs(manifest,prior,hazard);sys.path[:0]=[str(prior),str(hazard)]
 from spec import ROOM_FEATURES,GLOBAL_FEATURES
 RF,GF=list(ROOM_FEATURES),list(GLOBAL_FEATURES);T,R=8,5
 X=np.zeros((T,R,len(RF)),np.float32);G=np.zeros((T,len(GF)),np.float32)
 for k in ('measured_K','current_pred_K','idle_pred_K'):X[:,:,RF.index(k)]=295.
 X[:,:,RF.index('gain_K_per_kW')]=.45;X[:,:,RF.index('prediction_sigma_K')]=.05;X[:,:,RF.index('thermal_memory')]=.4;X[:,:,RF.index('stable')]=1.
 X[:,:,RF.index('area_cells')]=10;X[:,:,RF.index('outdoor_K')]=288;X[:,:,RF.index('ahu_area_fraction')]=.2
 for k,v in [('clock_hour',14.),('weekday',1.),('measured_tank_K',335.),('inferred_room_cap',3.),('num_rooms',5.),('comfort_low_K',294.),('comfort_high_K',297.),('schedule_now',1.),('schedule_soon',1.)]:G[:,GF.index(k)]=v
 y=np.array([[0,0,0,0,0],[4,0,0,0,0],[15,2,0,0,0],[3,0,0,0,0],[.5,0,0,0,0],[0,0,0,0,0],[3,0,0,0,0],[1,0,0,0,0]],float);total=y.sum(1);G[:,GF.index('headcount_gateway')]=total;G[:,GF.index('headcount_delta')]=np.r_[0,np.diff(total)]
 # Deliberately artificial native wider band at aggregate=0/service disabled,
 # and on aggregate OOS to verify fallback; no assertions based on truth.
 prop=np.zeros_like(y,bool);prop[:,0]=True;prop[:,1]=True
 ctx={k:np.ones(T,bool) for k in E.CONTEXT};ctx['native_ctx_empty']=np.zeros(T,bool);ctx['native_ctx_eod']=np.zeros(T,bool);ctx['native_gate'][0]=False
 e={'X':X,'global_X':G,'X_valid':np.isfinite(X),'global_valid':np.isfinite(G),'count_now':y,'count_action':y.copy(),'native_vacant':prop,'native_counts':np.ones_like(y),'native_confidence':np.full_like(y,.005),'context':ctx,'total':total,'plan':{'id':'synthetic-only','arm':'raw_count','group_id':'fixture'},'data_sha256':'synthetic','receipt_sha256':'synthetic','native_context_sha256':'synthetic'}
 out=E.evaluate_episode(e,models,hm,RF,GF);json.dumps(out,allow_nan=False)
 for v in models:
  for b,r in out['models'][v].items():
   assert r['scoped_count_metrics']['all']['now']['all_raw_model_predictions']['scored_room_ticks']==T*R
   assert r['conditioning']['aggregate_noninteger_ticks']==1 and r['conditioning']['aggregate_above_RK_ticks']==1
   assert r['conditioning']['target_now_any_room_gt_K_despite_aggregate_support_ticks']>=1
   assert r['native_veto']['all']['not_enabled_outside_service_native_fallbacks']==4
   assert r['native_veto']['all']['unsupported_native_fallbacks']>=4
 assert out['hazard']['H2']['exact_alias_of_H1']
 pooled=E.aggregate_arm([out]);json.dumps(pooled,allow_nan=False)
 print('Frozen models x/schedule/event/persistence stock/augmented/expanded and H1/H2 alias: synthetic five-room fixture passes; no real label or data access.')
if __name__=='__main__':
 a=argparse.ArgumentParser();a.add_argument('--manifest',type=Path);a.add_argument('--prior-dir',type=Path);a.add_argument('--hazard-dir',type=Path);x=a.parse_args();r=unittest.TextTestRunner(verbosity=2).run(unittest.defaultTestLoader.loadTestsFromTestCase(Basics));assert r.wasSuccessful()
 if x.manifest:integration(x.manifest,x.prior_dir,x.hazard_dir)
