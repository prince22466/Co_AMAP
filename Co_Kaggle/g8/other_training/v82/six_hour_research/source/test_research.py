import unittest,numpy as np
from pathlib import Path
from daily_belief import DailyBelief
from hazard_history import HazardHistory
from branch_selector import BranchSelector
class TestResearch(unittest.TestCase):
 def test_belief_cold_start_exact(self):
  b=DailyBelief(2,blend=.5)
  p=np.array([.002,.7]);m=np.array([.002,1.3])
  q,v,f=b.update(70,True,p,m,1.)
  np.testing.assert_array_equal(q,p);np.testing.assert_array_equal(v,m)
 def test_daily_only_completed_history(self):
  b=DailyBelief(2,days_min=1,blend=1.,span=0,projection=False)
  for t in range(24,60):b.update(t,True,np.array([.01,.99]),np.array([.01,.99]),1.)
  self.assertIsNone(b.prior(30,True,1.))
  b.update(0,True,np.array([.8,.2]),np.array([.8,.2]),1.)
  p,_,_,_=b.prior(30,True,1.);np.testing.assert_allclose(p,[.01,.99],atol=1.e-6)
 def test_daily_unmodified_evidence(self):
  b=DailyBelief(2,days_min=1,blend=1.,span=0)
  for t in range(24,60):b.update(t,True,np.array([.01,.99]),np.array([.01,.99]),1.)
  b.update(0,True,np.array([.5,.5]),np.array([.5,.5]),1.)
  q,_,_=b.update(30,True,np.array([.8,.2]),np.array([.8,.2]),1.)
  self.assertLess(q[0],.8);np.testing.assert_allclose(b.P[30],[.8,.2],atol=1.e-7)
 def test_projection_preserves_count(self):
  q,m=DailyBelief._project(np.array([.1,.4,.7]),np.array([.1,.8,1.4]),2.)
  self.assertAlmostEqual(m.sum(),2.);self.assertTrue(np.all(q<=m))
 def test_hazard_no_current_day_future(self):
  h=HazardHistory(2,min_days=1,span=0)
  for t in range(24,100):h.observe(t,True,[.01,.01]if t<60 else [.9,.01],0.)
  self.assertIsNone(h.predict())
  h.observe(0,True,[.01,.01],0.);h.observe(50,True,[.01,.01],0.)
  p,n=h.predict((3,12,24))
  self.assertLess(p[0,0],.05);self.assertGreater(p[1,0],.8);self.assertLess(p[2,1],.05)
 def test_hazard_missing_not_vacancy(self):
  h=HazardHistory(1,min_days=1,span=0)
  for t in list(range(24,51))+list(range(60,100)):h.observe(t,True,[.01],0.)
  h.observe(0,True,[.01],0.);h.observe(50,True,[.01],0.)
  p,n=h.predict((3,6));self.assertEqual(n[0,0],0.);self.assertEqual(p[0,0],1.)
 def test_hazard_requires_compatible_day(self):
  h=HazardHistory(1,min_days=1)
  for t in range(24,60):h.observe(t,True,[.01],0.)
  h.observe(0,False,[.01],0.);self.assertIsNone(h.predict())
 def test_ranker_support_and_harm(self):
  X=np.tile([1.,0.,.1],(10,1));Y=np.tile([-.005,0.,0.],(10,1))
  model=dict(X=X.tolist(),Y=Y.tolist(),mode=['light']*5+['warm']*5,K=[4]*10,scale=[1]*3,variants=[['light',4],['warm',4]],min_support=4,penalty=1.,radius=1.,min_gain=.001)
  # Warm looks better but creates a large temperature excursion.
  for i in range(5,10):model['Y'][i]=[-.02,0.,.7]
  s=BranchSelector(model);self.assertEqual(s.choose([1.,0.,.1]),('light',4));self.assertIsNone(s.choose([0.,0.,.1]));self.assertIsNone(s.choose([1.,5.,.1]))
 def test_ranker_portable(self):
  x=np.tile([1.,0.,.1],(5,1));m=dict(X=x.tolist(),Y=[[-.01,0,0]]*5,mode=['light']*5,K=[4]*5,scale=[1]*3,variants=[['light',4]],min_support=5)
  self.assertEqual(BranchSelector(m).choose([1.,0.,.1]),('light',4))
if __name__=='__main__':unittest.main()

class TestPhysicalMotifs(unittest.TestCase):
 def setUp(self):
  import ast,math
  from types import SimpleNamespace
  code=Path(__file__).parent.parent/'repo/Co_Kaggle/g8/other_training/v81/causal_service/compact_submission/controller.py'
  # Exact native quantization helper; no full simulator or hidden reading.
  m=ast.parse(code.read_text());node=next(n for n in m.body if isinstance(n,ast.FunctionDef)and n.name=='_v82_quant_row')
  ns={'np':np,'math':math,'AdaptiveBuildingActor':type('Dummy',(),{}),'V82_COUNTER':{}}
  exec(compile(ast.Module(body=[node],type_ignores=[]),'native_quant','exec'),ns)
  exec(compile((Path(__file__).parent/'branch_policy.py').read_text(),'branch_policy.py','exec'),ns)
  self.ns=ns
  u={'zones':[{'damper':3},{'damper':4},{'damper':5}],'pressure':0,'supply':1,'recirc':2,'run':0};self.u=u
  a=SimpleNamespace(AIR=.764,AIR_RHO_CP=1.2072,COOL_COP=3.5,FAN_EFF=.9,MAX_FLOW_M3_S=7.,adaptive_hvac=False,hvac_id=None,ctx_now=True,ctx_soon=True,ctx_eod_off=False,ctx_empty=False,holiday_mode=False,ctx_hod=16.,ctx_weekday=True,ctx_people=2.,total_zones=3,mpc_enabled=True,_v73_planner_blocked=False,_dayrx_failed=False,
       slices={id(u):slice(0,3)},areas={id(u):np.full(3,1/3)},baseline=SimpleNamespace(comfort=(294.,297.),morning=6.,evening=19.,_v73_complete_mapping=True),response=SimpleNamespace(gain=np.array([.25,.25,.25]),memory=np.array([.4,.4,.4]),sigma=np.array([.025,.025,.025])),
       _v83_pocc=np.array([.01,.08,.8]),_v83_count_forecast=np.array([.01,.08,1.]),_v83_pocc_future=np.array([[.01,.08,.8],[.02,.1,.9]]),_r3_flow_gap=np.array([10.,10.,0.]),_r3_flow_count=np.array([0,0,1]))
  a._running_limits=lambda:SimpleNamespace(min_damper=.1,min_peak=1.,max_recirc=.7)
  a._emergency_risk=lambda *args:np.zeros(3,bool)
  self.a=a;self.x=np.array([296.8,296.9,297.]);self.F=np.array([297.10,297.20,297.25]);self.low=np.full(3,294.);self.high=np.full(3,297.);self.lower=(self.low-self.F)/a.response.gain
  self.c=np.array([-.8,-1.,.4,-.2,-.2,-.2],np.float32);self.d=np.array([1],np.int32)
  air=a.AIR*np.sqrt(5*(1+float(self.c[0])))*(.5*(1+self.c[3:].astype(float)))
  self.base=(air,air*285.,np.zeros(3))
 def test_candidate_legal_and_dry(self):
  z=self.ns['context'](self.a,self.u,301.,self.x,np.zeros(3),self.lower,self.low,self.high,self.c,self.d,self.base,False)
  self.assertIsNotNone(z)
  selected=0
  for mode in self.ns['MOTIFS']:
   row=self.ns['candidate'](self.a,self.u,301.,self.x,self.lower,self.low,self.high,self.c,self.d,self.base,z,mode)
   if row is None:continue
   selected+=1;c=self.c.copy();d=self.d.copy()
   ar,intercept,valves=self.ns['emit'](row,self.a,self.u,c,d,self.base)
   self.assertTrue(np.all(c>=-1.)and np.all(c<=1.));self.assertTrue(np.all(valves==0));self.assertTrue(np.isfinite(ar).all())
   if d[0]:
    self.assertTrue(np.all((1+c[3:])*.5>=.1-1.e-7));self.assertGreaterEqual(2000*(1+c[0])/2,200.-1.e-4)
    self.assertLessEqual((1+c[2])*.5,.7+1.e-7)
  self.assertGreater(selected,0)
 def test_veto_and_invalid_no_change(self):
  self.a._v73_planner_blocked=True
  self.assertIsNone(self.ns['context'](self.a,self.u,301.,self.x,np.zeros(3),self.lower,self.low,self.high,self.c,self.d,self.base,False))
  self.a._v73_planner_blocked=False
  self.assertIsNone(self.ns['context'](self.a,self.u,301.,self.x,np.ones(3),self.lower,self.low,self.high,self.c,self.d,self.base,False))

class TestPortableTeacher(unittest.TestCase):
 def test_portable_tree(self):
  from teacher_model import PortableForest
  model=PortableForest([dict(feature=[0,-2,-2],threshold=[.5,-2,-2],left=[1,-1,-1],right=[2,-1,-1],value=[0.,.2,.8])])
  np.testing.assert_allclose(model.predict([[.1],[.5],[.6]]),[.2,.2,.8])
