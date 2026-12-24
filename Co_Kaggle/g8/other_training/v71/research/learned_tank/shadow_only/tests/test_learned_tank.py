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
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"src"))
import build_experiment as build

HERE=Path(__file__).resolve().parent
REPO=Path(os.environ["V71_REPO"]).resolve()
V68=REPO/"Co_Kaggle/g8/submissions/submission-nb - Version 68.ipynb"
V71=Path(os.environ.get("V71_CANDIDATE", REPO/"Co_Kaggle/g8/submissions/submission-nb - Version 71.ipynb")).resolve()
EXPERIMENT=HERE.parent/"test_template.ipynb"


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


class FixedPredictor:
    def __init__(self,result):self.result=result;self.calls=0
    def predict(self,*args):self.calls+=1;return self.result

class LearnedTankTests(unittest.TestCase):
    def keywords(self,g,**kwargs):
        s=g[2].V71TankSafety()
        kw=dict(actual=310.5,reference=310.5,native_target=310.,
                rate_bounds=((2.5-s.EPS,2.5+s.EPS),(.5-s.EPS,.5+s.EPS)),
                pred=g[2].TankPrediction(True,.95,1.,.5,.025,288),
                water_kw=1000.*4.18*.108*math.sqrt(20.)/3600.,gain_bound=1.3,
                supply_lo=150.,supply_hi=305.,low=310.,high=350.,eps=s.EPS,
                budget_K=.018,already_used_K=0.,capacity_kwh_per_K=s.C,
                shell_kw_per_K=s.UA,step_hours=1./12.)
        kw.update(kwargs);return kw

    def test_build_unchanged_published_base(self):
        old=json.loads(V71.read_bytes());new=json.loads(EXPERIMENT.read_bytes())
        self.assertEqual(hashlib.sha256(V71.read_bytes()).hexdigest(),build.BASE_SHA)
        self.assertTrue(''.join(new['cells'][1]['source']).startswith(''.join(old['cells'][1]['source'])))
        self.assertEqual(old['cells'][2],new['cells'][2])
        self.assertEqual(EXPERIMENT.read_bytes(),build.render(V71.read_bytes(),(HERE.parent/"src/tank_optimizer.py").read_text()))

    def test_no_model_exact_published_v71_gateway(self):
        seq=[observation(t,water=350.-.5*t,room=293.+.2*t,outdoor=270.+2*t) for t in range(12)]
        seq.extend([observation(12,water=np.nan),observation(13,room=np.nan),
                    observation(14,clock=False),observation(15,water=321.,outdoor=310.)])
        with organizer(V71,"orig") as a,organizer(EXPERIMENT,"null") as b:
            for _ in range(2):
                for i,x in enumerate(seq):
                    x0=call(a,x.copy(),i==0);x1=call(b,x.copy(),i==0)
                    for k in x0:self.assertEqual(x0[k].tobytes(),x1[k].tobytes())

    def test_stateful_model_commits_once_after_each_final_action(self):
        import tempfile
        stub="""
class TankCommitFixture:
    def __init__(self):self.rows=[];self.resets=0
    def reset(self):self.resets+=1
    def predict(self,*args):return TankPrediction(False,0.,0.,0.,.025,288)
    def commit(self,b,obs,actor,prior,storage):
        # Record prior actual vectors only, not current output. All active,
        # abstention and unsupported decisions must still advance this once.
        self.rows.append(tuple({k:v.copy() for k,v in a.items()} for a in prior))
        return bool(np.isfinite(obs).all())
def _TANK_LEARNED_FACTORY():return TankCommitFixture()
"""
        with tempfile.TemporaryDirectory() as tmp:
            nb=Path(tmp)/'synthetic_commit.ipynb'
            nb.write_bytes(build.render(V71.read_bytes(),(HERE.parent/"src/tank_optimizer.py").read_text(),stub))
            seq=[observation(t,water=350.-.5*t,room=293.+.1*t,outdoor=270.) for t in range(12)]
            with organizer(V71,"commit_base") as base,organizer(nb,"commit_test") as g:
                actions=[]
                for i,x in enumerate(seq):
                    a=call(g,x.copy(),i==0);ref=call(base,x.copy(),i==0)
                    for k in a:self.assertEqual(a[k].tobytes(),ref[k].tobytes())
                    s=g[0]._policy.storage_safety
                    self.assertEqual(s.learned_commits,i+1)
                    self.assertEqual(len(s._tank_predictor.rows),i+1)
                    hist=s._tank_predictor.rows[-1]
                    self.assertEqual(len(hist),min(i,2))
                    for observed,expected in zip(hist,actions[-2:]):
                        for k in observed:self.assertEqual(observed[k].tobytes(),expected[k].tobytes())
                    actions.append(a)
                initial=s
                call(g,seq[0].copy(),True)
                self.assertIsNot(g[0]._policy.storage_safety,initial)
                self.assertEqual(g[0]._policy.storage_safety.learned_commits,1)


    def test_1d_positive_optimum_and_packed_corner(self):
        with organizer(EXPERIMENT,"opt") as g:
            q=g[2].choose_positive_tank_retention(**self.keywords(g))
            self.assertIsNotNone(q);self.assertGreater(q.added_inventory_K_lower,0.)
            self.assertGreater(q.retained_gap_K_upper,.01)
            self.assertGreater(q.expected_value_kwh_lower,0.)
            self.assertLessEqual(q.estimated_remaining_risk_K_upper,.018)
            kw=self.keywords(g)
            self.assertEqual(g[2]._v71_native(q.action,310.,350.),q.issued_K)
            for rr in kw['rate_bounds'][0]:
                for ff in kw['rate_bounds'][1]:
                    at=g[2]._v71_slew(kw['actual'],q.issued_K,rr,ff)
                    rn=g[2]._v71_slew(kw['reference'],310.,rr,ff)
                    self.assertGreater(at,rn)
                    self.assertLessEqual(at-rn,q.risk_limited_gap_cap_K+kw['eps'])

    def test_low_probability_and_long_wait_abstains(self):
        with organizer(EXPERIMENT,"low") as g:
            for pred in (g[2].TankPrediction(True,.005,12.,1.,.025,288),
                         g[2].TankPrediction(False,.99,0.,0.,.025,288),
                         g[2].TankPrediction(True,float('nan'),0.,1.,.025,288)):
                self.assertIsNone(g[2].choose_positive_tank_retention(**self.keywords(g,pred=pred)))

    def test_risk_duration_and_exhaustion_shrinks_cap(self):
        with organizer(EXPERIMENT,"risk") as g:
            a=g[2].choose_positive_tank_retention(**self.keywords(g))
            b=g[2].choose_positive_tank_retention(**self.keywords(g,pred=g[2].TankPrediction(True,.95,1.,18.,.025,288)))
            self.assertIsNotNone(a);self.assertIsNotNone(b)
            self.assertLess(b.retained_gap_K_upper,a.retained_gap_K_upper/10)
            self.assertIsNone(g[2].choose_positive_tank_retention(**self.keywords(g,already_used_K=.018)))
            self.assertIsNone(g[2].choose_positive_tank_retention(**self.keywords(g,pred=g[2].TankPrediction(True,.95,1.,1000.,.025,288))))

    def test_high_reference_real_retention_not_meter_credit(self):
        with organizer(EXPERIMENT,"high") as g:
            a=g[2].choose_positive_tank_retention(**self.keywords(g,actual=340.,reference=340.))
            self.assertIsNotNone(a)
            self.assertGreater(a.issued_K,339.5);self.assertLessEqual(a.issued_K,340.)
            self.assertGreater(a.positive_command_meter_penalty_kwh,0.)
            self.assertGreater(a.expected_value_kwh_lower,0.)
            # Native no-change already at current target: no genuine prevented
            # cooling -> impossible to manufacture a positive benefit.
            self.assertIsNone(g[2].choose_positive_tank_retention(**self.keywords(g,actual=340.,reference=340.,native_target=340.)))

    def test_explicit_training_delta_support(self):
        with organizer(EXPERIMENT,"label_support") as g:
            q=g[2].choose_positive_tank_retention(**self.keywords(g,pred=g[2].TankPrediction(True,.95,1.,.5,.005,288)))
            self.assertIsNotNone(q)
            self.assertLessEqual(q.retained_gap_K_upper,.005+self.keywords(g)['eps'])
            self.assertIsNone(g[2].choose_positive_tank_retention(**self.keywords(g,pred=g[2].TankPrediction(True,.95,1.,.5,0.,288))))


    def fixture(self,g,pred):
        call(g,observation(0,water=310.5,room=296.,outdoor=280.,now=0.,soon=0.,people=0.,hour=1.),True)
        p=g[0]._policy;s=g[2].LearnedTankSafety(FixedPredictor(pred));p.storage_safety=s;a=p.actor;b=p.baseline
        a.instant_boiler=False;s.valid=True;s.actual=s.reference=310.5
        s.tick=588;s.abs_tick=588
        s.rise=[2.5]*3;s.fall=[.5]*3;s.rates=(2.5,.5)
        s.rate_bounds=((2.5-s.EPS,2.5+s.EPS),(.5-s.EPS,.5+s.EPS))
        a.hours_until_next_occupancy=5.
        a.response.material_forecast=(np.array([296.]),np.array([295.99]));a.response.sigma[:]=.01
        obs=observation(0,water=310.5,room=296.,outdoor=280.,now=0.,soon=0.,people=0.,hour=1.)
        native={"continuous_action":np.full(7,-1.,np.float32),"discrete_action":np.zeros(2,np.int32)}
        self.assertTrue(s.supports_stock(b,a))
        return p,s,a,b,obs,native

    def test_learned_immediate_surprise_service_uses_safe_native_target(self):
        with organizer(EXPERIMENT,"early") as g:
            p,s,a,b,obs,native=self.fixture(g,g[2].TankPrediction(True,.95,1.,.5,.025,288))
            result,target,modified=s.decide(b,obs,a,native)
            self.assertTrue(modified);self.assertEqual(target,310.)
            self.assertTrue(action_space().contains(result))
            actual=g[2]._v71_native(result['continuous_action'][3],310.,350.)
            self.assertGreater(actual-310.,.01)
            self.assertEqual(s.learned_hold_spells,1);self.assertEqual(s._tank_mode,'learned')
            s.finish(b,result,target,True)
            obs1=observation(1,water=actual,room=296.,outdoor=280.,now=1.,soon=0.,people=1.,hour=1.)
            # Fixture clock starts from same public stamp; explicitly align
            # prior policy tick so rate and actual command observation are adjacent.
            s.tick=s._clock(b,obs)
            s.prepare(b,obs1,a)
            self.assertEqual(s.reference,310.)
            request={"continuous_action":np.ones(7,np.float32),"discrete_action":np.ones(2,np.int32)}
            got,target,changed=s.decide(b,obs1,a,request)
            self.assertTrue(changed);self.assertTrue(action_space().contains(got))
            self.assertEqual(got['continuous_action'][3],np.float32(1.))
            self.assertEqual(got['continuous_action'][4],np.float32(1.))
            self.assertLess(got['continuous_action'][6],np.float32(1.))
            self.assertEqual(s.active_gap_steps,1);self.assertEqual(s.compensated_active_steps,1)
            self.assertEqual(s.unprotected_active_gap_steps,0)
            self.assertLessEqual(s.max_model_risk_K,a.base_margin)
            # If early service continues beyond expected risk, required
            # continuation remains bounded; no future new holds allowed.
            for j in range(1,17):
                nativeT=g[2]._v71_native(got['continuous_action'][3],310.,350.)
                new=g[2]._v71_slew(s.actual,nativeT,*s.rates)
                s.finish(b,got,target,True)
                ob=observation(j+1,water=new,room=296.,outdoor=280.,now=1.,people=1.,hour=1.)
                s.prepare(b,ob,a)
                self.assertFalse(s.fault_latched)
                if s.actual-s.reference<=s.EPS:break
                got,target,changed=s.decide(b,ob,a,request)
                self.assertTrue(changed);self.assertEqual(got['continuous_action'][3],np.float32(1.))
            self.assertEqual(s.actual,s.reference);self.assertEqual(s.actual,350.)
            self.assertEqual(s.unprotected_active_gap_steps,0)
            self.assertTrue(s.hold_disabled);self.assertGreater(s.cumulative_budget_exhaustions,0)
            self.assertEqual(s.learned_active_gap_steps,s.active_gap_steps)
            self.assertEqual(s.learned_compensated_active_steps,s.compensated_active_steps)
            self.assertGreater(s.learned_cumulative_overshoot_steps,0)
            self.assertGreater(s.learned_max_cumulative_overshoot_K,0.)

    def test_one_admission_fixed_future_native_floor(self):
        with organizer(EXPERIMENT,"fixed_path") as g:
            p,s,a,b,obs,native=self.fixture(g,g[2].TankPrediction(True,.95,1.,.5,.025,288))
            out,target,changed=s.decide(b,obs,a,native)
            self.assertTrue(changed);self.assertEqual(s._tank_predictor.calls,1)
            t1=g[2]._v71_native(out['continuous_action'][3],310.,350.)
            s.finish(b,out,target,True);s.tick=s._clock(b,obs)
            ob=observation(1,water=t1,room=296.,outdoor=280.,now=0.,soon=0.,people=0.,hour=1.)
            s.prepare(b,ob,a)
            got,target,changed=s.decide(b,ob,a,native)
            self.assertEqual(s._tank_predictor.calls,1)
            self.assertEqual(got['continuous_action'][3],np.float32(-1.))
            self.assertEqual(target,310.)
            self.assertEqual(s.learned_hold_steps,1)
            self.assertEqual(s.learned_native_continuation_steps,1)
            s.finish(b,got,target,changed)
            s.prepare(b,observation(2,water=310.,room=296.,outdoor=280.,now=0.,soon=0.,people=0.,hour=1.),a)
            self.assertEqual(s.actual,s.reference);self.assertIsNone(s._tank_mode)

    def test_expired_frozen_horizon_continue_native_and_latch(self):
        with organizer(EXPERIMENT,"expired") as g:
            p,s,a,b,obs,native=self.fixture(g,g[2].TankPrediction(True,.95,1.,.5,.025,2))
            s.actual=s.reference=340.;s.tick=s._clock(b,obs);s.abs_tick=s.tick
            out,target,modified=s.decide(b,obs,a,native)
            self.assertTrue(modified);self.assertEqual(s._tank_predictor.calls,1)
            native_target=g[2]._v71_native(out['continuous_action'][3],310.,350.)
            physical=g[2]._v71_slew(340.,native_target,*s.rates)
            s.finish(b,out,target,True)
            for i in range(1,6):
                ob=observation(i,water=physical,room=296.,outdoor=280.,now=0.,soon=0.,people=0.,hour=1.)
                s.prepare(b,ob,a)
                self.assertGreater(s.actual-s.reference,s.EPS)
                got,target,modified=s.decide(b,ob,a,native)
                self.assertEqual(got['continuous_action'][3],np.float32(-1.))
                self.assertEqual(s._tank_predictor.calls,1)
                physical=g[2]._v71_slew(s.actual,310.,*s.rates)
                s.finish(b,got,target,modified)
            self.assertEqual(s.learned_horizon_expiry_violations,1)
            self.assertGreater(s.learned_expired_gap_steps,0)
            self.assertTrue(s.hold_disabled)
            self.assertEqual(s.learned_hold_steps,1)

    def test_supported_model_no_value_does_not_restore_heuristic(self):
        with organizer(EXPERIMENT,"no_value") as g:
            p,s,a,b,obs,native=self.fixture(g,g[2].TankPrediction(True,.001,24.,1.,.025,288))
            s.days={0:[True,True,True],1:[True,True,True]}
            result,target,modified=s.decide(b,obs,a,native)
            self.assertIs(result,native);self.assertFalse(modified)
            self.assertEqual(s.learned_supported,1);self.assertEqual(s.learned_abstentions,1)
            self.assertEqual(s.hold_steps,0)

    def test_invalid_sensor_during_learned_hold_preserves_unverified_latch(self):
        with organizer(EXPERIMENT,"invalid_after_hold") as g:
            p,s,a,b,obs,native=self.fixture(g,g[2].TankPrediction(True,.95,1.,.5,.025,288))
            result,target,modified=s.decide(b,obs,a,native)
            self.assertTrue(modified);s.finish(b,result,target,True)
            s.tick=s._clock(b,obs)
            wrong=observation(1,water=310.0243,room=np.nan,outdoor=280.,now=0.,soon=0.,people=0.,hour=1.)
            s.prepare(b,wrong,a)
            self.assertTrue(s.fault_latched)
            self.assertGreater(s.learned_unverified_steps,0)
            self.assertIs(s,p.storage_safety)


    def test_primary_admission_preserves_exact_e119_cap_and_safety(self):
        with organizer(EXPERIMENT,"admission_cap") as g:
            p,old,a,b,obs,native=self.fixture(g,g[2].TankPrediction(False,0.,0.,0.,.025,288))
            s=g[2].LearnedAdmissionSafety(FixedPredictor(g[2].TankAdmissionForecast(True,.95,1.,288)))
            p.storage_safety=s
            s.valid=True;s.actual=s.reference=310.5;s.tick=s._clock(b,obs);s.abs_tick=s.tick
            s.rise=[2.5]*3;s.fall=[.5]*3;s.rates=(2.5,.5);s.rate_bounds=old.rate_bounds
            # e119 requires two prior heat days; learned recurrence can
            # substitute probability/hours without enlarging the exact cap.
            self.assertEqual(s._cap(a),old._cap(a) if old._tank_mode!='learned' else g[2].V71TankSafety._cap(old,a))
            cap=s._cap(a)
            out,target,modified=s.decide(b,obs,a,native)
            self.assertTrue(modified);self.assertEqual(target,310.)
            actual=g[2]._v71_native(out['continuous_action'][3],310.,350.)
            self.assertGreater(actual,310.);self.assertLessEqual(actual-310.,cap+s.EPS)
            self.assertEqual(s.admission_model_hold_steps,1)
            self.assertEqual(s.learned_hold_steps,1)
            self.assertEqual(s.learned_active_gap_steps,0)
            self.assertEqual(s.learned_max_admitted_gap_K,0.) # no utility-mode path
            self.assertEqual(s._cap(a),cap)

    def test_primary_unsupported_fallback_exact_and_low_value_decline(self):
        with organizer(EXPERIMENT,"admission_off") as g:
            p,old,a,b,obs,native=self.fixture(g,g[2].TankPrediction(False,0.,0.,0.,.025,288))
            def setup(pred):
                s=g[2].LearnedAdmissionSafety(FixedPredictor(pred))
                s.valid=True;s.actual=s.reference=310.5;s.tick=s._clock(b,obs);s.abs_tick=s.tick
                s.rise=[2.5]*3;s.fall=[.5]*3;s.rates=(2.5,.5);s.rate_bounds=old.rate_bounds
                s.days={0:[True,True,True],1:[True,True,True]}
                return s
            old.days={0:[True,True,True],1:[True,True,True]}
            good,_,changed=g[2].V71TankSafety.decide(old,b,obs,a,native)
            self.assertTrue(changed)
            s=setup(g[2].TankAdmissionForecast(False,.99,1.,288))
            got,_,changed=s.decide(b,obs,a,native)
            self.assertTrue(changed);self.assertEqual(s.admission_model_hold_steps,0)
            for k in good:self.assertEqual(good[k].tobytes(),got[k].tobytes())
            s=setup(g[2].TankAdmissionForecast(True,.001,24.,288))
            got,_,changed=s.decide(b,obs,a,native)
            self.assertFalse(changed);self.assertIs(got,native)
            self.assertEqual(s.admission_model_decline_steps,1)

if __name__=="__main__":unittest.main(verbosity=2)
