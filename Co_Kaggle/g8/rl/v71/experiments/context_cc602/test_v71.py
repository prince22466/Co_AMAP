"""Portable focused V71 regressions using the actual shipped organizer adapter.

No simulation, private observations, network, training, or protected cases.
Transport only is intercepted; both notebook code cells run as submitted.
"""
import contextlib
import hashlib
import importlib.util
import json
import math
import os
from pathlib import Path
import sys
import types
import unittest
from unittest.mock import patch

import numpy as np
from gymnasium import spaces
try:
    from . import build
except ImportError:
    import build

HERE=Path(__file__).resolve().parent
REPO=Path(os.environ.get("V71_REPO", HERE.parents[3])).resolve()
V68=REPO/"Co_Kaggle/g8/submissions/submission-nb - Version 68.ipynb"
V71=Path(os.environ.get("V71_CANDIDATE", HERE.parents[1]/"submissions/submission-nb - Version 71.ipynb")).resolve()


def example_metadata():
    return dict(n_continuous_action=7,n_discrete_action=2,
        temp_indices=[0],pressure_indices=[1,4],recirculation_indices=[2],water_indices=[3],
        comfort_temp_window=(294,297),eco_temp_window=(289,298),morning_start_hour=6,evening_start_hour=19,
        observation_field_names=[
            "hod_cos_000","hod_sin_000","dow_cos_000","dow_sin_000","ahs_ahu_1_outside_air_temperature_sensor",
            "hws_supply_water_temperature_sensor","VAV_1_zone_air_temperature_sensor","comfort_mode_now","comfort_mode_soon","num_occupants",
        ],
        action_normalization_metadata={k:dict(min_native_value=lo,max_native_value=hi,min_normalized_value=-1.,max_normalized_value=1.) for k,lo,hi in (
            ('supply_water_temperature_setpoint',310.,350.),('differential_pressure_setpoint',0.,20.),
            ('reheat_valve_percentage_command',0.,1.),('supply_air_damper_percentage_command',0.,1.),
            ('ahu_1_supply_air_temperature_setpoint',285.,305.))},
        ahu_zone_assignments={"ahu_1":["room_1"]},
        zone_action_indices={"VAV_1":{"supply_air_damper_percentage_command":5,"reheat_valve_percentage_command":6,}},
    )


def action_space():
    return spaces.Dict({"continuous_action":spaces.Box(-1,1,shape=(7,),dtype=np.float32),
                        "discrete_action":spaces.Box(0,1,shape=(2,),dtype=np.int32)})


def observation(t=0, *, water=348.5, room=296., outdoor=295., clock=True, day=2, hour=10., now=1., soon=1., people=1.):
    h,d=2*np.pi*(hour+t/12)/24,2*np.pi*day/7
    return np.array([np.cos(h) if clock else np.nan,np.sin(h),np.cos(d),np.sin(d),outdoor,water,room,now,soon,people],dtype=np.float32)


@contextlib.contextmanager
def organizer(notebook, tag):
    """Use organizer PolicyAgent, replacing only the relay transport classes."""
    got=[]
    class Server:
        def __init__(self,make_agent):self.agent=make_agent()
        def run(self):got.append(self.agent)
    mods={}
    for name,key,value in (
        ("remote_game_drivers.gymnasium_remote_driver.remote_agent","RemoteAgent",object),
        ("remote_game_drivers.hearth_integrations.gymnasium.gym_inference_server","GymInferenceServer",Server),
    ):
        m=types.ModuleType(name);setattr(m,key,value);mods[name]=m
    source=REPO/"Co_Kaggle/g8/competition_material/Data/kaggle_evaluation/smart_buildings_inference_server.py"
    spec=importlib.util.spec_from_file_location("_v71_official_adapter_"+tag,source)
    shipped=importlib.util.module_from_spec(spec)
    package=types.ModuleType("kaggle_evaluation");package.smart_buildings_inference_server=shipped
    model=types.ModuleType("_v71_model_"+tag)
    mods.update({spec.name:shipped,package.__name__:package,model.__name__:model})
    with patch.dict(sys.modules,mods):
        spec.loader.exec_module(shipped)
        for cell in json.loads(notebook.read_bytes())["cells"]:
            if cell["cell_type"]=="code":
                exec(compile("".join(cell["source"]),notebook.name,"exec"),model.__dict__)
        assert len(got)==1 and isinstance(got[0],shipped.PolicyAgent)
        yield got[0],shipped,model


def call(gateway, obs, start=False):
    a=action_space()
    result=gateway[0].choose_action(a,obs,{gateway[1].BUILDING_META_DATA:example_metadata()} if start else {})
    if not a.contains(result):
        raise AssertionError("Illegal organizer action")
    if result["continuous_action"].dtype!=np.float32 or result["discrete_action"].dtype!=np.int32:
        raise AssertionError("Wrong typed organizer action")
    return result


class SafetyTests(unittest.TestCase):
    def test_build_reproducible_exact_baseline_prefix(self):
        old=json.loads(V68.read_bytes());new=json.loads(V71.read_bytes())
        self.assertEqual(V71.read_bytes(),build.render(V68.read_bytes(),(HERE/"storage_optimizer.py").read_text()))
        self.assertEqual(old["cells"][2],new["cells"][2])
        self.assertEqual("".join(new["cells"][1]["source"]), "".join(old["cells"][1]["source"])+"\n\n"+(HERE/"storage_optimizer.py").read_text())
        self.assertIn("Version 71","".join(new["cells"][0]["source"]))

    def test_native_action_parity_through_organizer_and_two_resets(self):
        seq=[observation(t, water=350.-.5*t, room=293.+.2*t, outdoor=270.+2*t) for t in range(12)]
        seq.extend([observation(12,water=np.nan),observation(13,room=np.nan),
                    observation(14,clock=False),observation(15,water=321.,outdoor=310.)])
        with organizer(V68,"v68") as a, organizer(V71,"v71") as b:
            old_guard=None
            for _ in range(2):
                for i,x in enumerate(seq):
                    x0=call(a,x.copy(),i==0);x1=call(b,x.copy(),i==0)
                    for k in x0:self.assertEqual(x0[k].tobytes(),x1[k].tobytes())
                    g=b[0]._policy.storage_safety
                    self.assertEqual(g.hold_steps,0)
                    if i==0:
                        self.assertIsNot(g,old_guard);old_guard=g
                self.assertEqual(g.invalid_room_steps,1)
                self.assertEqual(g.invalid_tank_steps,1)

    def test_clock_gap_not_a_five_minute_sample(self):
        with organizer(V71,"gap") as g:
            a0=call(g,observation(0,water=348.5),True)
            policy=g[0]._policy;s=policy.storage_safety
            self.assertEqual(float(a0["continuous_action"][policy.baseline.water_supply]),-1.0)
            call(g,observation(3,water=347.0))
            self.assertEqual(s.clock_discontinuities,1);self.assertEqual(s.accepted_fall_samples,0)
            self.assertEqual(s.fall,[])
            call(g,observation(4,water=346.5))
            self.assertEqual(s.fall,[.5]);self.assertEqual(s.accepted_fall_samples,1)
            call(g,observation(5,water=np.nan))
            call(g,observation(6,water=345.5))
            self.assertEqual(s.fall,[]);self.assertEqual(s.accepted_fall_samples,1)
            call(g,observation(7,water=345.0))
            self.assertEqual(s.fall,[.5]);self.assertEqual(s.accepted_fall_samples,2)

    def test_same_scenario_latch_and_counters_survive_native_reset(self):
        with organizer(V71,"reset") as g:
            call(g,observation(0),True)
            p=g[0]._policy;s=p.storage_safety
            # Deliberately seed recorded prior failure in the same live policy.
            s.fault_latched=True;s.unprotected_active_gap_steps=5;s.post_quantization_rejections=3
            call(g,observation(1,room=np.nan))
            self.assertIs(p.storage_safety,s)
            self.assertIsNone(p.actor.response)
            self.assertTrue(s.fault_latched)
            self.assertEqual(s.unprotected_active_gap_steps,5)
            self.assertEqual(s.post_quantization_rejections,3)
            self.assertEqual(s.invalid_room_steps,1)
            call(g,observation(2))
            self.assertIs(s,p.storage_safety)
            self.assertTrue(s.fault_latched)
            self.assertEqual(s.unprotected_active_gap_steps,5)
            call(g,observation(0),True)
            new=g[0]._policy.storage_safety
            self.assertIsNot(new,s);self.assertFalse(new.fault_latched)
            self.assertEqual(new.unprotected_active_gap_steps,0)

    def supported_fixture(self, g):
        """Actual organizer actor+topology; measured support seeded explicitly."""
        call(g,observation(0,water=310.5,room=296.,outdoor=280.,now=0.,soon=0.,people=0.,hour=1.),True)
        p=g[0]._policy;s=p.storage_safety;a=p.actor;b=p.baseline
        a.instant_boiler=False
        s.valid=True;s.actual=s.reference=310.5
        s.rise=[2.5]*3;s.fall=[.5]*3;s.rates=(2.5,.5)
        s.rate_bounds=((2.5-s.EPS,2.5+s.EPS),(.5-s.EPS,.5+s.EPS))
        s.days={0:[True,True,True],1:[True,True,True]}
        a.hours_until_next_occupancy=5.
        a.response.material_forecast=(np.array([296.]),np.array([295.99]))
        a.response.sigma[:]=.01
        s.cal_return_errors=[.02]*s.CAL_TICKS
        s.cal_room_errors=[np.array([.02]) for _ in range(s.CAL_TICKS)]
        s.cal_bounds=[(280.,296.)]*s.CAL_TICKS
        s._profile=s._profile_support(b,a)
        obs=observation(0,water=310.5,room=296.,outdoor=280.,now=0.,soon=0.,people=0.,hour=1.)
        native={"continuous_action":np.full(7,-1.,np.float32),"discrete_action":np.zeros(2,np.int32)}
        self.assertTrue(s.supports_stock(b,a))
        return p,s,a,b,obs,native

    def test_positive_floor_hold_and_earliest_active_maximum_backup(self):
        with organizer(V71,"positive") as g:
            p,s,a,b,obs,native=self.supported_fixture(g)
            out,cmd,modified=s.decide(b,obs,a,native)
            self.assertTrue(modified);self.assertEqual(cmd,310.);self.assertEqual(s.hold_steps,1)
            self.assertTrue(action_space().contains(out))
            self.assertEqual(out['discrete_action'].tobytes(),native['discrete_action'].tobytes())
            self.assertEqual(out['continuous_action'][[0,1,2,4,5,6]].tobytes(),native['continuous_action'][[0,1,2,4,5,6]].tobytes())
            actual=g[2]._v71_native(out['continuous_action'][3],310.,350.)
            self.assertGreater(actual,310.);self.assertLessEqual(actual-310.,s._cap(a)+s.EPS)
            s.finish(b,out,cmd,True)
            obs1=observation(1,water=actual,room=296.,outdoor=280.,now=1.,soon=0.,people=1.,hour=1.)
            s.prepare(b,obs1,a)
            self.assertEqual(s.reference,310.);self.assertGreater(s.actual,310.)
            request={"continuous_action":np.ones(7,np.float32),"discrete_action":np.ones(2,np.int32)}
            got,target,changed=s.decide(b,obs1,a,request)
            self.assertTrue(changed);self.assertTrue(action_space().contains(got))
            self.assertEqual(s.active_gap_steps,1);self.assertEqual(s.compensated_active_steps,1)
            self.assertEqual(s.unprotected_active_gap_steps,0)
            self.assertLess(float(got['continuous_action'][6]),1.)
            self.assertEqual(got['continuous_action'][4],request['continuous_action'][4])
            # Native target remains byte-identical: no artificial reachable
            # target billing credit, even when actual water is still cold.
            self.assertEqual(got['continuous_action'][3].tobytes(),request['continuous_action'][3].tobytes())
            self.assertLessEqual(s.max_model_risk_K,a.max_step0_dev)
            # Every subsequent active interval uses the same native command;
            # gap never increases and converges naturally at 350K.
            for j in range(1,17):
                target_now=g[2]._v71_native(got['continuous_action'][3],310.,350.)
                actual_next=g[2]._v71_slew(s.actual,target_now,*s.rates)
                ref_next=g[2]._v71_slew(s.reference,target,*s.rates)
                self.assertLessEqual(actual_next-ref_next,s.actual-s.reference+4*s.EPS)
                s.finish(b,got,target,True)
                obsnext=observation(j+1,water=actual_next,room=296.,now=1.,people=1.,hour=1.)
                s.prepare(b,obsnext,a)
                self.assertFalse(s.fault_latched)
                if s.actual-s.reference<=s.EPS:break
                got,target,changed=s.decide(b,obsnext,a,request)
                self.assertTrue(changed)
                self.assertEqual(got['continuous_action'][3],np.float32(1.))
                self.assertTrue(action_space().contains(got))
            self.assertAlmostEqual(s.actual,s.reference,places=4)
            self.assertEqual(s.actual,350.)
            self.assertEqual(s.unprotected_active_gap_steps,0)
            self.assertLessEqual(s.max_context_spell_used_K,a.max_step0_dev)

    def test_missing_metadata_or_unreachable_higher_reference_denies_hold(self):
        with organizer(V71,"deny") as g:
            p,s,a,b,obs,native=self.supported_fixture(g)
            b.building_meta_data['header_resistance']=.02
            self.assertFalse(s.supports_stock(b,a))
            got,_,changed=s.decide(b,obs,a,native)
            self.assertFalse(changed);self.assertIs(got,native)
            b.building_meta_data['header_resistance']=0.
            s.actual=s.reference=330.
            native['continuous_action'][b.water_supply]=np.float32(-.025)
            got,_,changed=s.decide(b,obs,a,native)
            self.assertFalse(changed);self.assertIs(got,native)
            self.assertEqual(s.hold_steps,0)

    def test_post_float32_transaction_rejects_tighter_than_representable(self):
        with organizer(V71,"packing") as g:
            p,s,a,b,obs,native=self.supported_fixture(g)
            native['discrete_action'][:]=1;native['continuous_action'][:]=1.
            native['continuous_action'][6]=np.float32(.2345678)
            proposal=g[2]._v71_transaction(native,water=3,actual=310.001,ref=310.,
                  pressure=4,valves=[6],running=[True],water_kw=a.WATER,risk_K=1e-12,gain_bound=1.3,
                  active=True,temp_eps=4*s.EPS,native_target=350.,rate_bounds=s.rate_bounds,gap_limit=.002)
            self.assertIsNone(proposal)
            self.assertEqual(native['continuous_action'][6],np.float32(.2345678))

    def test_bad_earliest_service_gap_is_sticky(self):
        with organizer(V71,"transaction") as g:
            p,s,a,b,obs,native=self.supported_fixture(g)
            s.actual=322.5;s.reference=310.;s.context_gap_cap=.1;s.context_step_budget=.12
            native['continuous_action'][:]=1.;native['discrete_action'][:]=1
            out,target,changed=s.decide(b,obs,a,native)
            self.assertIsNone(changed);self.assertIs(out,native)
            self.assertTrue(s.fault_latched)
            self.assertEqual(s.unprotected_active_gap_steps,1)

    def test_context_actuation_bounds_and_directional_pack(self):
        with organizer(V71,"signed") as g:
            p,s,a,b,obs,native=self.supported_fixture(g)
            # Authentic positive-flow active request and calibrated interval
            # around a measured 290K SAT. cold positive, hot negative, mid.
            native['continuous_action'][:]=1.;native['discrete_action'][:]=1
            native['continuous_action'][6]=np.float32(.23456)
            kw=dict(water=3,actual=310.01,ref=310.,pressure=4,valves=[6],running=[True],
                    water_kw=a.WATER,risk_K=.12,gain_bound=1.3,active=True,native_target=350.,
                    rate_bounds=s.rate_bounds,gap_limit=.02,temp_eps=4*s.EPS)
            f0=g[2]._v71_decode_flow(native['continuous_action'],4,[6])[0]
            for direction in (1,-1,0):
                result=g[2]._v71_transaction(native,**kw,contextual=(np.array([289.8]),np.array([290.2]),np.array([direction])))
                self.assertIsNotNone(result);out,_,_,_,_,local_bound,_,used=result
                self.assertTrue(used);self.assertEqual(out['continuous_action'][3],np.float32(1.))
                f1=g[2]._v71_decode_flow(out['continuous_action'],4,[6])[0]
                errs=[f1*(310.01-z)-f0*(310.-z) for z in (289.8,290.2)]
                if direction>0:self.assertGreaterEqual(min(errs),0.)
                if direction<0:self.assertLessEqual(max(errs),0.)
                self.assertAlmostEqual(local_bound,max(map(abs,errs))*a.WATER,places=8)

if __name__=="__main__":unittest.main(verbosity=2)
