import math,unittest
from types import SimpleNamespace as NS
from pathlib import Path
import numpy as np
def cls(name):
 class Base:
  def reset(self):
   self._jr_prev=self.response=self.baseline=None
 x={'AdaptiveBuildingActor':Base,'np':np,'math':math}
 exec(compile(Path(__file__).with_name(name+'.py').read_text(),name,'exec'),x)
 return x['AdaptiveBuildingActor']
def setup(name,n=4):
 o=cls(name)();o.reset();u={};sl=slice(0,n);o.ctx_people=0;o.ctx_tank=344.;o.holiday_mode=False;o.instant_boiler=False;o.ctx_weekday=True;o.ctx_hod=5.
 o.baseline=NS(ahus=[u],comfort=(294.,298.));o.slices={id(u):sl};o.areas={id(u):np.full(n,1/n)};o._ahu_index=lambda u:0
 o._elec_gas_weights=lambda h,w:(np.ones(len(h)),np.full(len(h),.6))
 o.hvac_id=NS(max_recirc=.7,min_damper=.1,min_peak=1.,estimate_next_tank=lambda t,i:t,get_ahu_max_flow=lambda i:5.);o.AIR=.5;o.AIR_RHO_CP=1.2;o.WATER=.4;o.DISCHARGE=308.15;o.FAN_EFF=.7;o.base_margin=.018;o.sigma_mult=.95
 o.response=NS(gain=np.full(n,.4),memory=np.full(n,.53),slab_temp=np.full(n,286.),ua_env=np.full(n,.004),slab_coupling=np.full(n,.035),sigma=np.full(n,.03),observed=(np.zeros(n),np.zeros(n)),last=np.full(n,286.),SLAB_ALPHA=.022)
 o._jr_n=np.full(n,90.);o._jr_qn=np.full(n,20.);o._jr_gram=np.zeros((n,7,7));o._jr_rhs=np.zeros((n,7))
 return o,sl
class Checks(unittest.TestCase):
 def test_cold_start(self):
  for name in ['overlay','econ']:
   o,sl=setup(name);o._jr_gram=None;s=np.full(4,286.);lo=np.full(4,276.)
   np.testing.assert_array_equal(o._jr_low(sl,s,s,250.,1.,294.,lo),lo)
 def test_occupied_and_missing(self):
  for name in ['overlay','econ']:
   o,sl=setup(name);s=np.full(4,286.);lo=np.full(4,276.)
   for outdoor,people in [(float('nan'),0),(250.,1),(300.,0)]:
    o.ctx_people=people;np.testing.assert_array_equal(o._jr_low(sl,s,s,outdoor,1.,294.,lo),lo)
 def test_horizon_and_bounds(self):
  for name in ['overlay','econ']:
   o,sl=setup(name);s=np.array([278.,282.,286.,300.]);lo=np.full(4,276.)
   for h in [1/12,0.5,1.,2.,3.]:
    a=o._jr_low(sl,s,s-.01,250.,h,294.,lo);assert np.isfinite(a).all() and (a>=276.).all() and (a<=294.11).all() and a[-1]==lo[-1]
if __name__=='__main__':unittest.main()
