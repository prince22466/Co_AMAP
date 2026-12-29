import unittest,math
from types import SimpleNamespace
import numpy as np
from minservice import minservice_rows
class TestMinimumService(unittest.TestCase):
 def setUp(self):
  self.a=SimpleNamespace(ctx_now=True,ctx_empty=False,ctx_eod_off=False,holiday_mode=False,AIR=1.,MAX_FLOW_M3_S=5.,AIR_RHO_CP=1.2,adaptive_hvac=False,hvac_id=None,_cur_ahu_idx=None,FAN_EFF=.9,COOL_COP=3.5)
  self.current=np.array([296.,297.]);self.idle=np.array([299.,300.]);self.gain=np.array([.25,.25])
  self.low=np.array([294.1,294.1]);self.high=np.array([296.8,296.8]);self.lower=(self.low-self.idle)/self.gain
  self.demand=np.clip(0.,self.lower,(self.high-self.idle)/self.gain)
  self.run=np.array([True,True]);self.sat=np.array([285.,287.]);self.rec=np.array([.7,.7]);self.peak=np.array([1.5,1.5]);self.air=np.array([[1.1,1.4],[1.2,1.4]]);self.valve=np.zeros_like(self.air);self.damp=[self.air[i]/self.peak[i] for i in range(2)]
 def run_rows(self):
  return minservice_rows(self.a,300.,297.,self.current,self.idle,self.gain,self.low,self.high,294.,298.,self.demand,self.lower,np.array([False,False]),np.array([.04,.04]),self.run,self.sat,self.rec,self.peak,self.damp,self.air,self.valve,None)
 def test_minimum_and_feasibility(self):
  rows,why=self.run_rows();self.assertTrue(rows,why)
  for sat,r,p,d,air,v,label in rows:
   self.assertTrue(np.all(air<self.air[0]));self.assertTrue((v==0).all());self.assertTrue((d>=.1).all() and (d<=1).all())
   for eps in [-1,1]:
    S=min(sat,r*(297.+eps*.25)+(1-r)*300.)
    t=(self.idle+eps*.02+self.gain*air*S)/(1+self.gain*air)
    self.assertTrue((t>=294.-2e-6).all() and (t<=298.+2e-6).all())
   self.assertTrue(np.allclose(air,p*d,rtol=0,atol=1e-12))
 def test_mixed_abstains(self):
  self.demand[0]=1.;self.assertEqual(self.run_rows()[0],[])
 def test_low_temp_abstains(self):
  self.idle[0]=293.;self.assertEqual(self.run_rows()[0],[])
 def test_no_context(self):
  self.a.ctx_now=False;self.assertEqual(self.run_rows()[0],[])
if __name__=='__main__':unittest.main()
