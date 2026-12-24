"""Small invariant checks on the scratch inverse-response experiment."""
import math, sys, pathlib, unittest
from types import SimpleNamespace
import numpy as np
P=pathlib.Path(__file__).parent
class Base:
    def _build_candidates(self,*args): return self.native
class Case(unittest.TestCase):
    def setUp(self):
        scope=dict(AdaptiveBuildingActor=Base,np=np,math=math)
        exec((P/'coast2.py').read_text(),scope);self.a=scope['AdaptiveBuildingActor']()
        a=self.a; a.hvac_id=SimpleNamespace(min_damper=.1,min_peak=1.,max_recirc=.7,get_ahu_max_flow=lambda i:18.5)
        a._running_limits=lambda:None
        unit={};a.baseline=SimpleNamespace(ahus=[unit]);a._cur_ahu_idx=0;a.slices={id(unit):slice(None)}
        self.cur=np.array([294.,294.1]);self.idle=np.array([293.9,294.]);self.g=np.array([.3,.24]);self.m=np.array([.55,.59])
        a.ctx_now=a.ctx_soon=True;a.ctx_people=2.;a.ctx_tank=350.; a.DISCHARGE=308.15;a.AIR=.7635003;a.AIR_RHO_CP=1.2072;a.WATER=.560814;a.horizon=10;a.decisions={}
        a.response=SimpleNamespace(sigma=np.array([.04,.04]),memory=self.m)
        a.native=(np.array([True]),np.array([305.]),np.array([.7]),np.array([1.]),[np.ones(2)],np.ones((1,2)),np.zeros((1,2)),['p10'])
    def menu(self,vac=None):
        low=np.array([294.04]*2);high=np.array([296.96]*2)
        return self.a._build_candidates(270.,294.05,self.cur,self.idle,self.g,low,high,294.,297.,
                    np.array([.5,.1]),np.array([.5,.1]),np.zeros(2,dtype=bool) if vac is None else vac)
    def test_native_preserved(self):
        a=self.a;ret=self.menu();self.assertGreater(len(ret[0]),1)
        for ix in range(7):np.testing.assert_equal(ret[ix][0],a.native[ix][0])
        self.assertEqual(ret[7][0],'p10')
    def test_pulses_fulfil_the_gain_model_and_volume_floor(self):
        a=self.a;rs=self.menu();run,sat,rec,pk,dm,ar,vl,names=rs
        for i,k in enumerate(names):
            if k=='p10':continue
            h=int(k.split('_')[-1]);s=min(sat[i],rec[i]*294.05+(1.-rec[i])*270.)
            q=np.minimum(vl[i]*a.WATER*(a.ctx_tank-s),ar[i]*(a.DISCHARGE-s))
            x=(self.idle+self.g*(q+ar[i]*s))/(1.+self.g*ar[i]);f=self.idle+self.m*(x-self.cur)
            self.assertTrue(np.all(x>=294.04-1e-8));self.assertTrue(np.all(x<=296.96+1e-8))
            for t in range(1,h):
                nxt=f;f=f+self.m*(nxt-x);x=nxt
                self.assertTrue(np.all(x>=294.04-1e-8))
            self.assertTrue(np.all(ar[i]+1e-8>=h*a.AIR*a.hvac_id.min_peak*a.hvac_id.min_damper))
            self.assertTrue(np.all((vl[i]>=0)&(vl[i]<=1)))
    def test_measurement_and_custom_limit_fallback(self):
        self.a.ctx_tank=np.nan;self.assertIs(self.menu(),self.a.native)
        self.a.ctx_tank=350.;self.a._running_limits=lambda:self.a.hvac_id
        self.assertIs(self.menu(),self.a.native)
    def test_vacancy_and_pressure(self):
        self.a.ctx_people=0;self.assertIs(self.menu(),self.a.native)
        self.a.ctx_people=2;self.a.hvac_id.get_ahu_max_flow=lambda _:1e-5
        self.assertIs(self.menu(),self.a.native)
if __name__=='__main__':unittest.main()
