"""Small deterministic tests of attempt_1 contract and legal proposals."""
import unittest,sys,math,json
from pathlib import Path
from types import SimpleNamespace as NS
import numpy as np
p=Path(__file__).resolve().parent
nb=Path(sys.argv.pop(1));sys.path.insert(0,str(Path.cwd()))
from Co_Kaggle.g8.rl.common.simulator import load_controller
T=load_controller(81,path=nb)
G=T.get_action.__globals__
class CoordinationTest(unittest.TestCase):
 def setUp(self):
  self.u={'run':0,'pressure':0,'supply':1,'recirc':2,'zones':[{'damper':3},{'damper':4}]}
  self.x=np.array([295.,295.]);self.F=self.x.copy();self.g=np.array([.15,.15]);self.low=np.array([294.04]*2);self.high=np.array([296.96]*2)
  self.lower=(self.low-self.F)/self.g;self.dem=np.clip(0.,self.lower,(self.high-self.F)/self.g)
  self.c=np.array([-.8,-1.,.4,-.6,-.6]);self.d=np.array([1]);ar=np.array([.2,.2]);self.base=(ar,ar*285.,np.zeros(2))
  self.a=NS(slices={id(self.u):slice(0,2)},ctx_now=True,ctx_soon=True,ctx_eod_off=False,ctx_empty=False,holiday_mode=False,mpc_enabled=True,_v73_planner_blocked=False,_dayrx_failed=False,
       baseline=NS(comfort=(294.,297.),_v73_complete_mapping=True),
       response=NS(gain=self.g,memory=np.array([.8,.8]),sigma=np.array([.01,.01])),ctx_tank=330.,instant_boiler=False,
       _running_limits=lambda:None,_ahu_index=lambda u:0,areas={id(self.u):np.array([.5,.5])},MAX_FLOW_M3_S=10.,AIR_RHO_CP=1.2,AIR=1.,WATER=.1,
       DISCHARGE=330.,FAN_EFF=.65,COOL_COP=3.,adaptive_hvac=False,base_margin=.02,sigma_mult=1.,horizon=3,
       _step_weights=lambda *a:(np.full(4,.01),np.full(4,.01),np.ones(4,bool),.01,.01,1.),
       _emergency_risk=lambda *a:(False,False),_v73_planning_intent=None)
  self.a._v74_rollout_score=self.score
  G['V82_A1_COUNTER'].clear();G['V82_A1_MODE']='joint'
 def score(self,run,sat,rec,peak,air,valve,*args):
  n=len(run);cost=np.arange(n,dtype=float)*.01+.1;cost[0]=1.
  self.rows=(run,sat,rec,peak,air,valve)
  return cost,np.tile(cost[:,None],(1,2)),np.zeros((n,2,3,2)),np.zeros((n,2,3,2))
 def choose(self):
  return G['_a1_choose'](self.a,self.u,300.,self.x,self.dem,self.lower,self.low,self.high,self.c,self.d,self.base,False)
 def test_coast_all_inside(self):
  G['V82_A1_MODE']='coast'
  row=self.choose();self.assertIsNotNone(row);self.assertFalse(row[0]);self.assertEqual(row[-1],'off');np.testing.assert_equal(row[5],np.zeros(2))
 def test_blocked(self):
  self.a._v73_planner_blocked=True
  self.assertIsNone(self.choose());self.assertEqual(G['V82_A1_COUNTER']['veto_planner_blocked'],1)
 def test_cold_room_blocks_off(self):
  G['V82_A1_MODE']='coast';self.x[0]=294.01
  self.assertIsNone(self.choose());self.assertEqual(G['V82_A1_COUNTER']['off_proposed'],0)
 def test_hot_room_blocks_off(self):
  G['V82_A1_MODE']='coast';self.x[0]=296.99
  self.assertIsNone(self.choose())
 def test_uncertainty_blocks_off(self):
  G['V82_A1_MODE']='coast';self.a.response.sigma[:]=.3
  self.F[:]=296.7;self.lower[:]=(self.low-self.F)/self.g
  self.assertIsNone(self.choose())
 def test_nonfinite_input(self):
  self.a.ctx_tank=float('nan');self.assertIsNone(self.choose())
 def test_legal_grid(self):
  self.choose()
  if hasattr(self,'rows'):
   run,sat,rec,peak,air,valve=self.rows
   self.assertTrue(np.all((sat>=285)&(sat<=305)))
   self.assertTrue(np.all((rec>=0)&(rec<=.7+1e-8)))
   self.assertTrue(np.all((peak>=1-1e-8)&(peak<=1.6+1e-8)))
   self.assertTrue(np.all((valve>=0)&(valve<=1)))
 def test_no_hidden_information(self):
  self.assertIsNone(self.a._v73_planning_intent)
  G['V82_A1_MODE']='coast';self.assertIsNotNone(self.choose())
 def test_multi_step_pulse(self):
  G['V82_A1_MODE']='pulse'
  self.x[:]=296.98;self.F[:]=297.20
  self.lower=(self.low-self.F)/self.g;self.dem=np.clip(0.,self.lower,(self.high-self.F)/self.g)
  self.c[3:]=-.8;ar=np.full(2,.1);self.base=(ar,ar*285.,np.zeros(2))
  row=self.choose()
  self.assertIsNotNone(row)
  self.assertTrue(row[0]);self.assertTrue(row[-1].startswith('pulse'))
  self.assertTrue(np.all(row[5]>ar));self.assertTrue(np.all(row[6]==0))
 def test_bypass_inferior_score_and_resources(self):
  G['V82_A1_MODE']='coast'
  def worse(run,*args):
   n=len(run);cost=np.arange(n,dtype=float)+1.
   return cost,np.tile(cost[:,None],(1,2)),np.zeros((n,2,3,2)),np.zeros((n,2,3,2))
  self.a._v74_rollout_score=worse
  row=self.choose();self.assertIsNotNone(row);self.assertEqual(row[-1],'off')
  self.assertLess(G['V82_A1_COUNTER']['proxy_saving'],0)
 def test_thermal_guard_still_applies(self):
  G['V82_A1_MODE']='coast'
  def worse(run,*args):
   n=len(run);hot=np.zeros((n,2,3,2));hot[1:]=.04
   return np.arange(n)+1.,np.ones((n,2)),np.zeros_like(hot),hot
  self.a._v74_rollout_score=worse
  self.assertIsNone(self.choose());self.assertEqual(G['V82_A1_COUNTER']['guard_reject'],1)
 def test_direct_duty_cooldown(self):
  G['V82_A1_MODE']='duty';self.a._v72_call_tick=300
  row=self.choose();self.assertIsNotNone(row);self.assertEqual(row[-1],'direct_off')
  self.a._v72_call_tick=301;self.assertIsNone(self.choose())
  self.a._v72_call_tick=302;self.assertIsNone(self.choose())
  self.a._v72_call_tick=303;self.assertIsNotNone(self.choose())
 def test_direct_duty_emergency_veto(self):
  G['V82_A1_MODE']='duty';self.a._v72_call_tick=300
  self.a._emergency_risk=lambda *a:(True,False)
  self.assertIsNone(self.choose())
 def test_dry_exact_zero_in_all_proposals(self):
  G['V82_A1_MODE']='broad_continuous'
  self.x[:]=296.98;self.F[:]=297.20
  self.lower=(self.low-self.F)/self.g;self.dem=np.clip(0.,self.lower,(self.high-self.F)/self.g)
  row=self.choose()
  self.assertIsNotNone(row)
  self.assertTrue(hasattr(self,'rows'))
  np.testing.assert_array_equal(self.rows[-1],np.zeros_like(self.rows[-1]))
  np.testing.assert_array_equal(row[6],np.zeros_like(row[6]))
  self.assertGreater(G['V82_A1_COUNTER']['dry_zero_snap'],0)
if __name__=='__main__':unittest.main()
