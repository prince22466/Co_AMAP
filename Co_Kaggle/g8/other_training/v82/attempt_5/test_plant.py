import unittest, numpy as np
from plant import Plant,actual_flow,coil_heat,min_pressure_equal_heat,choose_charge_target,horizon_plant_candidates,plan_hot_water_trajectory
from energy_balance import tank_step
class Tests(unittest.TestCase):
 def setUp(self):self.p=Plant(np.array([.108,.108,.216]),.12,2.,.98,1.5*1000*4180.,5.6,.5)
 def test_min_pressure_exact(self):
  p=self.p;air=np.array([285.,290.,287.]);a=np.array([200.,100.,250.]);req=np.array([1600.,1000.,2000.])
  row=min_pressure_equal_heat(p,340.,air,a,req);self.assertIsNotNone(row);dp,v,pump=row
  self.assertAlmostEqual(max(v),1.);np.testing.assert_allclose(coil_heat(p,340.,air,a,dp,v),req,atol=1e-5)
  f=actual_flow(p,dp,v);self.assertAlmostEqual(pump,float(f.sum()*dp*1e5/p.efficiency))
 def test_no_demand(self):
  row=min_pressure_equal_heat(self.p,310.,[290,290,290],[200,100,250],[0,0,0]);self.assertEqual(row[0],0.);self.assertEqual(row[2],0.)
 def test_infeasible(self):
  self.assertIsNone(min_pressure_equal_heat(self.p,310.,[290,290,290],[1,1,1],[500,0,0]))
 def test_tank_off_conserves(self):
  t,q,l,r=tank_step(340,310,300,0,300,6.27e6,5.6,.5,False)
  self.assertEqual(q,0.);self.assertLess(t,340);self.assertGreater(t,339);self.assertLess(abs(r),1e-6)
 def test_tank_coil_positive(self):
  t,q,l,r=tank_step(320,335,300,10000,300,6.27e6,5.6,.5,True)
  self.assertGreater(q,0.);self.assertLessEqual(t,335.);self.assertLess(abs(r),1e-6)
 def test_charge_never_negative(self):
  t,q,l,r=tank_step(340,310,300,0,300,6.27e6,5.6,.5,True)
  self.assertEqual(q,0.);self.assertLess(abs(r),1e-6)
 def test_equivalent_menu(self):
  q=np.array([900.,800.,1100.]);a=np.array([200.,100.,250.]);s=np.array([285.,290.,287.])
  out=horizon_plant_candidates(self.p,325.,300.,s,a,q)
  self.assertGreater(len(out),0)
  for row in out:np.testing.assert_allclose(coil_heat(self.p,row['temperature_K'],s,a,row['pressure_bar'],row['valves']),q,atol=1e-5)
 def test_dynamic_no_heat(self):
  p=self.p;Q=np.zeros((8,3));S=np.full_like(Q,285.);A=np.full_like(Q,500.)
  v=plan_hot_water_trajectory(p,340.,np.full(8,300.),S,A,Q,np.ones(8),np.ones(8))
  self.assertIsNotNone(v);self.assertTrue(all(not q['enabled'] for q in v['path']))
  self.assertEqual(v['operating_cost'],0.)
 def test_dynamic_precharge(self):
  p=Plant(np.array([.108]),0.,2.,.98,1.5*1000*4180.,5.6,.5)
  H=12;Q=np.zeros((H,1));Q[7:]=6000.;S=np.full_like(Q,285.);A=np.full_like(Q,500.)
  v=plan_hot_water_trajectory(p,310.,np.full(H,290.),S,A,Q,np.ones(H),np.ones(H))
  self.assertIsNotNone(v);self.assertTrue(any(q['charge_W']>0 for q in v['path'][:7]))
  for q in v['path']:self.assertLess(abs(q['residual_J']),1.e-6)
if __name__=='__main__':unittest.main()
