"""Deterministic notebook-level tests; no simulation, hidden labels or scores."""
import sys,json,unittest,hashlib
from pathlib import Path
from types import SimpleNamespace as NS
from unittest.mock import patch
import numpy as np
r=Path(__file__).resolve().parent.parent;p=r/'v81_compact';root=r.parent.parent
sys.path.insert(0,str(root/'repo'))
from Co_Kaggle.g8.rl.common.simulator import load_controller,validate_action
nb=p/'submission-nb - Version 81.ipynb';T=load_controller(81,path=nb);g=T.get_action.__globals__
from _g8v81_adaptive_flow_occupancy import FlowOccupancy
from _g8v81_adaptive_hybrid_context import HybridContext

class ReviewTests(unittest.TestCase):
 def flow(self,max_events=180):return FlowOccupancy(3,max_events=max_events,margin_enabled=True,alt_enabled=False,state_weight=.15)
 def likelihood(self):return np.tile([.01,.01,.96,.01,.01],(3,1))
 def test_failed_solve_no_cached_vacancies(self):
  f=self.flow();q=self.likelihood();f.observe(0,q)
  with patch.object(f,'_solve',return_value=None):
   self.assertIsNone(f.observe(2,q));self.assertFalse(f.valid);self.assertIsNone(f.observe(2,q))
  self.assertFalse(f.valid)
 def test_invalid_input_no_cached_vacancies(self):
  f=self.flow();q=self.likelihood();f.observe(0,q);q[0,0]=np.nan
  self.assertIsNone(f.observe(1,q));self.assertFalse(f.valid)
 def test_success_and_cached_valid(self):
  f=self.flow();q=self.likelihood();f.observe(0,q);x=f.observe(2,q)
  self.assertIsNotNone(x);self.assertTrue(f.valid);self.assertEqual(int(x[0].sum()),2);x=f.observe(2,q);self.assertEqual(int(x[0].sum()),2);self.assertTrue(f.valid)
 def test_overflow_waits_for_observed_empty(self):
  f=self.flow(1);q=self.likelihood()
  with patch.object(f,'_solve',return_value=None):
   for n in [1,2,1,2,1,2]:self.assertIsNone(f.observe(n,q))
  self.assertTrue(f.overflow);self.assertFalse(f.valid);self.assertLessEqual(len(f.N),1);self.assertEqual(len(f.P),len(f.N));self.assertIsNotNone(f.observe(0,q));self.assertFalse(f.overflow);self.assertTrue(f.valid)
 def test_unsolved_deferred_has_no_confidence(self):
  f=self.flow();q=self.likelihood();f.observe(0,q);self.assertIsNone(f.observe(2,q,solve=False));self.assertFalse(f.valid)
 def test_hybrid_does_not_expose_failed_cached_margins(self):
  actor=NS();f=self.flow();f.observe(0,self.likelihood());f.valid=False
  ctx=object.__new__(HybridContext);ctx.pulse=NS(prepare=lambda a:None,previews={id(actor):(None,None,None,f)});ctx.heat=NS(prepare=lambda a:None);ctx.rom=None
  self.assertIsNone(ctx.prepare(actor));self.assertIsNone(actor._r3_flow_gap);self.assertIsNone(actor._r3_flow_count)
  f.valid=True;ctx.prepare(actor);np.testing.assert_array_equal(actor._r3_flow_gap,f.margin)
 def actor(self,**flags):
  a=NS(_v83_open_prior=np.array([[.2,.25]]),holiday_mode=False,ctx_eod_off=False,ctx_empty=False,ctx_now=True,ctx_soon=True,mpc_enabled=True,_v73_planner_blocked=False,_dayrx_failed=False,baseline=NS(comfort=(294.,297.),_v73_complete_mapping=True),response=NS(gain=np.array([.2,.3]),pending=None),_emergency_risk=lambda *a:(False,False));a.__dict__.update(flags);return a
 def prior(self,a,out=302.):
  current=np.array([296.,296.]);idle=np.array([296.2,296.5]);low=np.array([294.,294.]);high=np.array([297.,297.]);return idle,g['_v83_state_idle'](a,None,out,current,idle,low,high,slice(0,2))
 def test_prior_native_gate(self):
  for flag,value in [('_v73_planner_blocked',True),('_dayrx_failed',True),('mpc_enabled',False)]:
   idle,(result,change)=self.prior(self.actor(**{flag:value}));np.testing.assert_array_equal(idle,result);self.assertIsNone(change)
 def test_prior_incomplete_mapping(self):
  a=self.actor();a.baseline._v73_complete_mapping=False;idle,(result,change)=self.prior(a);np.testing.assert_array_equal(idle,result);self.assertIsNone(change)
 def test_prior_nonfinite_outside(self):
  idle,(result,change)=self.prior(self.actor(),out=np.nan);np.testing.assert_array_equal(idle,result);self.assertIsNone(change)
 def test_prior_valid_still_operates(self):
  idle,(result,change)=self.prior(self.actor());self.assertIsNotNone(change);np.testing.assert_allclose(result-idle,[.2,.25],atol=1.e-12)
 def test_open_veto_incomplete_mapping(self):
  u={'run':0};a=self.actor(ctx_now=False,ctx_people=0.);a.slices={id(u):slice(0,2)};a.baseline._v73_complete_mapping=False;base=object();self.assertIs(g['_r4_open'](a,u,302.,None,None,None,None,None,None,None,base,False),base)
 def test_coast_veto_mpc_disabled(self):
  u={'run':0};a=self.actor(mpc_enabled=False);a.slices={id(u):slice(0,2)};base=object();self.assertIs(g['_v83_coast'](a,u,302.,None,None,None,None,None,None,None,base,False),base)
 def test_optional_models_can_use_numpy_traversal(self):
  for model in [g['_v81_pulse_model'],g['_v81_heat_model']['clf'],g['_v81_heat_model']['reg'],g['_v81_prior_model']['model']]:
   x=np.zeros((4,model.n_features_in_));x[1,:]=np.nan;x[2,:]=1.;x[3,:]=-1.
   expected=model._raw(x);np.testing.assert_array_equal(expected,model._raw(x,native=False))

if __name__=='__main__':
 suite=unittest.defaultTestLoader.loadTestsFromTestCase(ReviewTests);out=unittest.TextTestRunner(verbosity=2).run(suite);assert out.wasSuccessful();(p/'review_tests.json').write_text(json.dumps({'tests':out.testsRun,'failures':len(out.failures),'errors':len(out.errors),'notebook_sha256':hashlib.sha256(nb.read_bytes()).hexdigest()},indent=2)+'\n')
