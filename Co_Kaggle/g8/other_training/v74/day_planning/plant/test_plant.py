"""Standalone tests; four/six still require actual notebook replays."""
from pathlib import Path
from types import SimpleNamespace
import unittest
import numpy as np
class Native:
    def dispatch(self,*a,**k):return self.native
class Parent:pass
G=dict(AdaptiveBuildingActor=Native,TransferPolicy=Parent)
exec(Path(__file__).with_name('overlay.py').read_text(),G)
Book=G['PlantDayBook'];Actor=G['AdaptiveBuildingActor']
class Tests(unittest.TestCase):
    def test_completed_not_partial(self):
        b=Book()
        for s in range(72,288):b.begin(s,True,(0,));b.work[s]=8
        b.begin(0,True,(0,));self.assertIsNone(b.future(True))
        for s in range(1,288):b.begin(s,True,(0,));b.work[s]=2
        b.begin(0,True,(0,));b.work[:]=50;self.assertTrue(np.all(b.future(True)==2))
        self.assertIsNone(b.future(False));b.begin(5,True,(0,));self.assertIsNone(b.future(True))
    def test_room_order_invalidates(self):
        b=Book()
        for s in range(288):b.begin(s,True,(0,1));b.work[s]=3
        b.begin(0,True,(0,1));self.assertTrue(np.all(b.future(True)==3));b.begin(1,True,(1,0));self.assertIsNone(b.future(True))
    def fixture(self):
        b=Book()
        for s in range(288):b.begin(s,True,(0,));b.work[s,0]=[2.,2.]
        for s in range(12):b.begin(s,True,(0,))
        actor=Actor();actor._plant_book=b;actor._plant_supported=actor.ctx_now=actor.ctx_weekday=True
        actor._v73_planner_blocked=actor.ctx_empty=actor.ctx_eod_off=False
        u=dict(run=0,recirc=0,supply=1);actor.slices={id(u):slice(0,1)};actor.areas={id(u):np.ones(1)}
        actor._v73_note=lambda *args:None;actor._emergency_risk=lambda *args:(False,False)
        actor.WEEKDAY_PRICE=actor.WEEKEND_PRICE=np.full(24,16.);actor.GRID_CARBON=np.full(24,90.);actor.GAS_PRICE_USD_KWH=.025;actor.GAS_CARBON_KG_KWH=.182
        actor.COOL_COP=3.5;actor.baseline=SimpleNamespace(comfort=(292.,297.))
        actor.response=SimpleNamespace(gain=np.array([.1]),sigma=np.array([.1]),slab_coupling=np.array([.02]),ua_env=np.array([.002]))
        actor.native=(np.array([.5]),np.array([.5*290.]),np.zeros(1))
        cont=np.array([.4,-.5],np.float32);disc=np.ones(1);return actor,u,cont,disc
    def call(self,a,u,c,d):return a.dispatch(u,303.,np.array([296.]),np.array([-1.]),np.array([-42.]),np.array([292.]),np.array([297.]),c,d)
    def test_dominating_forecast_selects_plant_only(self):
        a,u,c,d=self.fixture();r=self.call(a,u,c,d);self.assertLess(c[1],-.5);self.assertEqual(d[0],1.);self.assertEqual(float(c[0]),float(np.float32(.4)));self.assertIs(r[0],a.native[0]);self.assertIs(r[2],a.native[2]);self.assertGreater(a._plant_book.reserved.sum(),0.);self.assertGreaterEqual(295.+float(c[1])*10,285.)
    def test_cheap_future_abstains(self):
        a,u,c,d=self.fixture();a._plant_book.days[True][1][:,:,1]=0.;self.assertIs(self.call(a,u,c,d),a.native);self.assertEqual(c[1],-.5)
    def test_invalid_fallback(self):
        for prop in ['_v73_planner_blocked','ctx_empty','ctx_eod_off']:
            a,u,c,d=self.fixture();setattr(a,prop,True);self.assertIs(self.call(a,u,c,d),a.native)
        a,u,c,d=self.fixture();a.native[2][:]=.2;self.assertIs(self.call(a,u,c,d),a.native)
    def test_no_cold_charge(self):
        a,u,c,d=self.fixture();a.response.sigma[:]=80.;self.assertIs(self.call(a,u,c,d),a.native)
if __name__=='__main__':unittest.main()
