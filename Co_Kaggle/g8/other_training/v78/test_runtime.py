"""Small deterministic tests using the exact controller cell packaged for submission."""
import copy
import hashlib
import json
from pathlib import Path
import tempfile
import types
import unittest
from unittest import mock
import numpy as np
from build import build, HERE, SUBS, HASH


def helpers():
    nb = json.loads((SUBS/'submission-nb - Version 78.ipynb').read_text())
    src = ''.join(nb['cells'][1]['source'])
    tag = 'from kaggle_evaluation import smart_buildings_inference_server'
    assert src.count(tag)==1
    g = types.ModuleType('v78_test')
    g.smart_buildings_inference_server=types.SimpleNamespace(Policy=object)
    exec(compile(src.replace(tag,''),'V78','exec'),g.__dict__)
    return g


G = helpers()
W = np.array([302.,302.])
T = np.array([297.,296.])
Z = np.zeros(2)
N = np.ones(2)

def run_day(h, dow, arrival=80, *, n=2, outside=302., error=.5):
    m=np.full(n,297.); w=np.full(n,outside); zeros=np.zeros(n); ones=np.ones(n)
    for slot in range(288):
        actual = m+error if arrival<=slot<=arrival+3 else m
        h.begin(dow,slot/12,1 if arrival<=slot<arrival+60 else 0,actual,w,6)
        h.commit(m,ones,zeros,zeros,zeros,w)


def choose(**kw):
    d=dict(current=np.array([296.8,295.8]),idle=np.array([297.48,296.]),gain=np.array([.4,.4]),
           memory=np.array([.5,.5]),sigma=np.array([.02,.02]),ret=296.,outside=302.,sat=285.,
           recirc=.7,peak=1.,native_d=np.array([.1,.4]),prev_air=np.array([.5,.4]),
           bias=np.full((3,2),.5),active=np.ones(2,bool),band=(293.,297.),min_d=.1,
           air_scale=1.,max_flow=3.,w_elec=.0004,fan_eff=.8,air_cp=1.2,cop=3.)
    d.update(kw)
    return G.v77_choose(**d)


class OpeningTests(unittest.TestCase):
    def test_alignment_and_no_candidate_training(self):
        h=G.OpeningHistory77()
        for slot in range(7):
            h.begin(0,slot/12,int(slot>=3),T+(slot==4)*.5,W,6)
            # At k=2, the forecast is T; only request 4 can reveal its .5 K miss.
            h.commit(T,N,Z,Z,Z,W)
            if slot==3:self.assertNotIn(0,h.record['samples'])
        np.testing.assert_array_equal(h.record['samples'][0][0],np.full(2,.5))
        self.assertEqual(len(h.days[0]),0)  # don't train on this opening while acting on it
        self.assertIsNone(h.forecast)

    def test_quick_adaptation_shift_and_no_room_pseudoreplication(self):
        for rooms in [1,32]:
            h=G.OpeningHistory77()
            run_day(h,0,arrival=108,n=rooms)
            self.assertIsNone(h.forecast)
            a=np.full(rooms,297.);w=a+5
            for slot in range(110):
                h.begin(1,slot/12,int(slot>=108),a,w,6)
                if slot==71:self.assertIsNone(h.forecast)  # nominal 06:00 is NOT the learned opening
                if slot==107:self.assertGreater(h.forecast.max(),0.)
            self.assertEqual(len(h.days[0]),1)

    def test_weekend_is_separate_and_forecast_never_bridges_gap(self):
        h=G.OpeningHistory77();run_day(h,4)
        h.begin(5,0,0,T,W,6);self.assertEqual(len(h.days[0]),1);self.assertIsNone(h.forecast)
        h.begin(5,.25,0,T,W,6)
        self.assertFalse(h.days[0]);self.assertFalse(h.queue);self.assertIsNone(h.forecast)
        h.begin(None,np.nan,0,T,W,6);self.assertIsNone(h.last)

    def test_cold_start_late_start_continuous_occupancy(self):
        h=G.OpeningHistory77()
        for slot in range(150,288):
            h.begin(0,slot/12,int(slot>=156),T,W,6)
            h.commit(T,N,Z,Z,Z,W)
        h.begin(1,0,1,T,W,6)
        self.assertFalse(h.days[0]);self.assertIsNone(h.record)

    def test_weather_fades_distant_history(self):
        def strength(weather):
            h=G.OpeningHistory77();run_day(h,0)
            for slot in range(80):
                h.begin(1,slot/12,0,T,np.full(2,weather),6)
            return h.forecast.max()
        self.assertGreater(strength(302.),5*strength(318.))

    def test_archive_memory_is_bounded_and_transaction_is_independent(self):
        h=G.OpeningHistory77()
        for day in range(9):run_day(h,day%7)
        self.assertLessEqual(len(h.days[0]),5)
        self.assertLessEqual(len(h.recent),6);self.assertLessEqual(len(h.queue),2)
        q=copy.deepcopy(h);q.days[0][0]['samples'][0][0][0]+=1.
        self.assertNotEqual(q.days[0][0]['samples'][0][0][0],h.days[0][0]['samples'][0][0][0])

    def test_only_safe_quantized_room_commands(self):
        choice=choose()
        self.assertIsNotNone(choice)
        _, q, air, supply=choice
        self.assertAlmostEqual(supply,285.)
        self.assertGreater(q[0],.1);self.assertLess(q[1],.4)
        np.testing.assert_array_equal(q,((2*q-1).astype(np.float32).astype(float)+1)/2)
        np.testing.assert_array_equal(q,air)
        self.assertLessEqual(np.max(abs(q-np.array([.1,.4]))),.250001)

    def test_unsupported_cold_and_capacity_leave_native(self):
        self.assertIsNone(choose(bias=None))
        self.assertIsNone(choose(bias=np.zeros((3,2))))
        self.assertIsNone(choose(max_flow=.01))
        self.assertIsNone(choose(idle=np.full(2,292.)))
        self.assertIsNone(choose(active=np.zeros(2,bool)))
        self.assertIsNone(choose(urgency=np.array([np.nan,.5])))


    def test_midnight_and_short_vacancy_do_not_rephase_old_evidence(self):
        for prior_empty in (0,1,2):
            h=G.OpeningHistory77();run_day(h,0)
            for k in range(prior_empty):
                h.begin(1,k/12,0,T,W,6)
            for k in range(prior_empty, prior_empty+4):
                h.begin(1,k/12,1,T,W,6)
                self.assertIsNone(h.forecast)
                self.assertIsNone(h.record)
                self.assertFalse(h.pending)
            self.assertEqual(len(h.days[0]),1)

    def test_off_grid_and_nonfinite_temperature_do_not_form_residuals(self):
        for hod,meas in ((4.02,T),(4.,np.array([np.nan,296.]))):
            h=G.OpeningHistory77();run_day(h,0)
            h.begin(1,hod,0,meas,W,6)
            self.assertIsNone(h.last);self.assertIsNone(h.forecast)
            self.assertFalse(h.queue);self.assertFalse(any(h.days))

    def test_weight_uses_scored_hour_across_tariff_and_day_boundaries(self):
        a=object.__new__(G.AdaptiveBuildingActor)
        a.tou_enabled=True;a.adaptive_hvac=False;a.num_ahus=1
        for request,day,hour in [(71,True,6),(4*288+287,False,0),(6*288+287,True,0)]:
            want=a._elec_gas_weights(np.array([hour]),day)[0][0]
            self.assertEqual(G.v77_meter_weight(a,request),want)
        self.assertNotEqual(G.v77_meter_weight(a,71),a._elec_gas_weights(np.array([5]),True)[0][0])

    def test_zero_native_flow_audit_is_finite(self):
        rows=[]
        with mock.patch.object(G,'V77_AUDIT',lambda *row:rows.append(row)),np.errstate(divide='raise',invalid='raise'):
            choose(min_d=0.,native_d=Z)
        self.assertTrue(any(row[0]!='native' for row in rows))
        self.assertTrue(all(np.isfinite(row[1:]).all() for row in rows))

    def test_missing_optional_diagnostic_globals(self):
        expected=choose()
        self.assertIsNotNone(expected)
        with mock.patch.dict(G.__dict__):
            G.__dict__.pop('V77_AUDIT',None)
            G.__dict__.pop('V77_SHADOW',None)
            actual=choose()
            self.assertIsNotNone(actual)
            self.assertEqual(expected[0],actual[0])
            np.testing.assert_array_equal(expected[1],actual[1])
            np.testing.assert_array_equal(expected[2],actual[2])
            self.assertEqual(expected[3],actual[3])

    def test_gateway_preserves_native_vetoes_and_custom_recirculation(self):
        a=object.__new__(G.AdaptiveBuildingActor)
        a._v77_history=types.SimpleNamespace(forecast=np.ones((3,2))*.5,air=None,last=71)
        b=a.baseline=types.SimpleNamespace(comfort=(293.,297.),_v73_complete_mapping=True)
        a.ctx_empty=a.ctx_eod_off=a.holiday_mode=a._v73_planner_blocked=a._dayrx_failed=False
        a.mpc_enabled=a.ctx_now=a.ctx_soon=True
        a.adaptive_hvac=False;a.hvac_id=None;a.tou_enabled=True;a.num_ahus=1
        u={'zones':[{'damper':0},{'damper':1}],'pressure':2,'supply':3,'recirc':4,'run':0}
        a.slices={id(u):slice(None)};a.areas={id(u):np.array([.5,.5])}
        a.vacant_limit=2.;a.AIR=1.;a.response=types.SimpleNamespace(gain=N*.4,memory=N*.5,sigma=N*.02)
        a._running_limits=lambda:types.SimpleNamespace(min_damper=.1,max_recirc=.9)
        current=np.array([296.8,295.8]);idle=np.array([297.48,296.]);low=N*293.;high=N*297.
        c=np.array([-.8,-.2,-.8,-1.,.6],np.float32);d=np.ones(1,np.int32)
        flow=(c[:2].astype(float)+1.)*.5*np.sqrt(5*(float(c[2])+1.));r=(flow,flow*285.,Z)
        def run():
            return a.dispatch(u,302.,current,Z,(low-idle)/.4,low,high,c,d)
        with mock.patch.object(G.AdaptiveBuildingActor.__bases__[0],'dispatch',return_value=r),                 mock.patch.object(G,'v77_choose',return_value=None) as chooser:
            before=c.copy()
            for obj,key in [(a,'_v73_planner_blocked'),(a,'ctx_empty'),(a,'_dayrx_failed'),(b,'_v73_complete_mapping')]:
                old=getattr(obj,key);setattr(obj,key,not old)
                self.assertIs(run(),r);self.assertFalse(chooser.called)
                np.testing.assert_array_equal(c,before)
                setattr(obj,key,old)
            self.assertIs(run(),r);self.assertEqual(chooser.call_count,1)
            self.assertAlmostEqual(chooser.call_args.args[8],.8,places=6)

    def test_build_rejects_wrong_base(self):
        with tempfile.TemporaryDirectory() as t:
            p=Path(t)/'other';p.write_bytes(b'{}')
            with self.assertRaises(ValueError):build(p,Path(t)/'V77')

if __name__=='__main__':unittest.main()
