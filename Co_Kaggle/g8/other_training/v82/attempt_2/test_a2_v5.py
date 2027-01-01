"""Deterministic opening LP objective/constraint and closing safety tests."""
import sys,unittest
from pathlib import Path
from types import SimpleNamespace as NS
import numpy as np
nb=Path(sys.argv.pop(1));sys.path.insert(0,str(Path.cwd()))
from Co_Kaggle.g8.rl.common.simulator import load_controller
T=load_controller(81,path=nb);G=T.get_action.__globals__
class TestA2(unittest.TestCase):
 def setUp(self):
  self.n=3;self.H=6;self.x=np.full(3,296.5);self.F=self.x+.25;self.g=np.full(3,.4);self.m=np.full(3,.85)
  self.Z,self.A=G['native_model'](self.x,self.F,self.g,self.m,self.H)
  self.pat=np.ones(self.H,bool);self.S=np.full(self.H,285.);self.R=np.full(self.H,.7);self.P=np.ones(self.H);self.area=np.ones(self.n)/self.n
  self.we=np.ones(self.H);self.U=np.full((self.H,self.n),297.);self.L=np.full((self.H,self.n),294.)
  self.args=(self.Z,self.A,self.pat,self.S,self.R,self.P,self.area,305.,self.x,self.we,.2,3.,4.,.23,.1,self.U,self.L)
 def test_phi_convex(self):
  d=np.linspace(-.2,.7,1001);v=G['_a2_phi'](d,True)
  self.assertTrue(np.all(v>=0));self.assertTrue(np.all(np.diff(v)>=-1e-12));self.assertTrue(np.all(np.diff(v,2)>=-1e-11))
  before=G['V82_A2_MODE'];G['V82_A2_MODE']='risk'
  try:np.testing.assert_allclose(G['_a2_phi'](np.array([.1,.3,.5]),True),[.1,.9,2.9],atol=1e-12)
  finally:G['V82_A2_MODE']=before
 def test_no_risk_matches_hinge(self):
  x=np.array([-.05,0,.1,.4,1.]);np.testing.assert_equal(G['_a2_phi'](x,False),np.maximum(0,x))
 def test_holding_penalizes_early_not_late(self):
  x=G['_a2_hold_cost'](self.A,self.g,self.m,self.x,305.,self.we,4,3.).reshape(self.H,self.n)
  self.assertTrue((x[:4]>=0).all());self.assertTrue((x[0]>x[1]).all());self.assertTrue((x[3]>x[4]).all());np.testing.assert_equal(x[4:],0.)
 def test_no_heat_gradient_no_holding(self):
  x=G['_a2_hold_cost'](self.A,self.g,self.m,self.x,290.,self.we,4,3.)
  np.testing.assert_equal(x,0.)
 def test_hard_solver_equivalence(self):
  a=G['r4_solve'](*self.args);b=G['_a2_solve'](*self.args)
  self.assertIsNotNone(a);self.assertIsNotNone(b);np.testing.assert_allclose(a['q'],b['q'],atol=1e-10,rtol=0);self.assertAlmostEqual(a['cost'],b['cost'],places=9)
 def test_soft_solver_equivalence(self):
  U=self.U.copy()+.65;args=self.args[:-2]+(U,self.L)
  W=np.ones_like(U)*.02;sh=self.U;sg=np.full_like(U,.05)
  a=G['solve_soft'](*args,soft_hi=sh,soft_weight=W,soft_sigma=sg)
  b=G['_a2_solve'](*args,soft_hi=sh,soft_weight=W,soft_sigma=sg)
  self.assertIsNotNone(a);self.assertIsNotNone(b);np.testing.assert_allclose(a['q'],b['q'],atol=1e-10,rtol=0);self.assertAlmostEqual(a['cost'],b['cost'],places=9)
 def test_holding_objective_exact(self):
  hc=G['_a2_hold_cost'](self.A,self.g,self.m,self.x,305.,self.we,4,3.)
  b=G['_a2_solve'](*self.args,hold=hc);self.assertIsNotNone(b)
  self.assertAlmostEqual(b['holding_cost'],float(hc@b['q'].ravel()),places=9)
  self.assertAlmostEqual(b['cost'],b['energy_cost']+b['comfort_cost']+b['holding_cost'],places=9)
 def test_risk_objective_exact(self):
  U=self.U.copy()+.65;args=self.args[:-2]+(U,self.L);W=np.ones_like(U)*.02;sh=self.U;sg=np.full_like(U,.05)
  b=G['_a2_solve'](*args,soft_hi=sh,soft_weight=W,soft_sigma=sg,risk=True);self.assertIsNotNone(b)
  d=b['temperature']-sh;phi=G['_a2_phi'];expect=np.sum(W*(.5*phi(d,True)+.5*phi(d+sg,True)))
  self.assertAlmostEqual(b['comfort_cost'],expect,places=9);self.assertTrue(np.all(b['temperature']<=U+1e-5))
 def test_off_is_zero_flow(self):
  pat=np.array([0,1,1,1,1,1],bool);args=self.args[:2]+(pat,)+self.args[3:]
  b=G['_a2_solve'](*args);self.assertIsNotNone(b);np.testing.assert_allclose(b['air'][0],0.,atol=0,rtol=0)
 def test_fixed_first_q(self):
  b=G['_a2_solve'](*self.args);self.assertIsNotNone(b)
  a=G['_a2_solve'](*self.args,first_q=b['q'][0]);self.assertIsNotNone(a);np.testing.assert_allclose(a['q'][0],b['q'][0],atol=1e-10,rtol=0)
 def test_close_rejects_missing_mapping(self):
  a=NS(slices={});b=(np.ones(3),np.ones(3),np.zeros(3));u={}
  r=G['_a2_close'](a,u,300.,self.x,np.zeros(3),np.zeros(3),self.x,self.x,{}, {},b,False)
  self.assertIs(r,b)
 def test_close_no_heating_override(self):
  u={'run':0};a=NS(slices={id(u):slice(0,3)},ctx_now=True,ctx_eod_off=False,ctx_empty=False,holiday_mode=False,mpc_enabled=True,_v73_planner_blocked=False,_dayrx_failed=False,baseline=NS(_v73_complete_mapping=True))
  b=(np.ones(3),np.ones(3),np.ones(3))
  r=G['_a2_close'](a,u,300.,self.x,np.zeros(3),np.zeros(3),self.x,self.x,{}, {0:1},b,False);self.assertIs(r,b)
 def test_balanced_risk_convex(self):
  before=G['V82_A2_MODE'];G['V82_A2_MODE']='risk_balanced'
  try:
   d=np.linspace(-.2,.7,1001);v=G['_a2_phi'](d,True)
   self.assertTrue(np.all(np.diff(v)>=-1e-12));self.assertTrue(np.all(np.diff(v,2)>=-1e-11))
   np.testing.assert_allclose(G['_a2_phi'](np.array([.12,.30,.50]),True),[.072,.612,2.412],atol=1e-12)
  finally:G['V82_A2_MODE']=before
 def test_history_weights_supported_only_completed_days(self):
  p=np.zeros((288,3,5));p[:,:,0]=1.;p[72:100,0,0]=0.;p[72:100,0,4]=1.
  head=np.zeros(288);head[72:100]=4.;valid=np.ones(288,bool)
  fn=G['_a2_history_open_weights'];row=(p,head,valid)
  self.assertIsNone(fn([row]*2,70,2,6,3))
  self.assertIsNone(fn([(p,head,np.zeros(288,bool))]*3,70,2,6,3))
  w=fn([row]*3,70,2,6,3);self.assertEqual(w.shape,(6,3))
  np.testing.assert_allclose(w.sum(-1),1.);np.testing.assert_allclose(w[0],np.full(3,1/3))
  self.assertTrue((w[1:,0]>w[1:,1]).all());self.assertTrue((w>0).all())
 def test_guard_rejects_more_first_service(self):
  fn=G['_a2_coast_resource_guard'];air=np.array([.1,.2]);q=np.array([1.,2.])
  self.assertTrue(fn(air,q,285.,.7,1.,air*.9,q*.9,285.,.7,1.,296.,303.,.2,3.))
  self.assertFalse(fn(air,q,285.,.7,1.,air*1.1,q*1.1,285.,.7,1.,296.,303.,.2,3.))
  self.assertFalse(fn(air,q,285.,.7,1.,air*.9,q*.9,285.,0.,1.6,296.,303.,.2,3.))
  self.assertFalse(fn(air,q,285.,.7,1.,air*.9,q*.9,285.,.7,1.,296.,303.,.2,float('nan')))
 def test_first_service_cap(self):
  base=G['_a2_solve'](*self.args);self.assertIsNotNone(base)
  # An explicit cap in the LP constrains the sum of first-interval q;
  # use a feasible slightly looser reference bound to test exact handling.
  row=np.zeros(self.H*self.n);row[:self.n]=1.
  cap=float(np.sum(base['q'][0]))+.01
  result=G['_a2_solve'](*self.args,terminal_extra=(row[None,:],np.array([cap])))
  self.assertIsNotNone(result);self.assertLessEqual(np.sum(result['q'][0]),cap+1e-8)
  fail=G['_a2_solve'](*self.args,terminal_extra=(row[None,:],np.array([0.])))
  self.assertIsNone(fail)
if __name__=='__main__':unittest.main()
