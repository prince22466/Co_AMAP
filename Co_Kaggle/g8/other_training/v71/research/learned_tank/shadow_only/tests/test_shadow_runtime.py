"""Research predictor exact actor parity and causal feature capture smoke.
No simulator, training, calibration, acceptance cases or actual model use.
Execute actual organizer relay adapter with synthetic observations.
"""
import contextlib,math,os,sys,unittest
from pathlib import Path
import numpy as np
from test_learned_tank import organizer,observation,V71,example_metadata,action_space

HERE=Path(__file__).resolve().parents[1]
SHADOW=HERE/'shadow_predictor_test.ipynb'
WARM=Path(os.environ.get('V71_TANK_SURVIVAL_ROOT',HERE.parent/'v71-tank-survival')).resolve()
from bundle_shadow import SOURCES,sha
assert {k:sha(WARM/k) for k in SOURCES}==SOURCES,'Unexpected frozen extraction source'
sys.path.insert(0,str(WARM))
from features_physical import capture_predict_inputs,finish_prediction,features_from_actor,static_actor_mapping
from spec import ROOM_FEATURES,GLOBAL_FEATURES
from tank_enriched_features import EnrichedTankFeatures

def call(gateway, obs, start=False):
    # Five-by-five stock-style public zone/floor lattice; exactly one
    # connected room. Incomplete geometry must instead abstain.
    b=example_metadata()
    z=np.array([[2,2,2,2,2],[2,1,1,1,2],[2,1,0,1,2],[2,1,1,1,2],[2,2,2,2,2]],dtype=np.int32)
    b["zone_map"]=z;b["floor_plan"]=z.copy()
    a=action_space()
    result=gateway[0].choose_action(a,obs,{gateway[1].BUILDING_META_DATA:b} if start else {})
    if not a.contains(result):raise AssertionError("Illegal organizer action")
    if result["continuous_action"].dtype!=np.float32 or result["discrete_action"].dtype!=np.int32:
        raise AssertionError("Wrong typed organizer action")
    return result

def fixture_sequence():
    seq=[observation(t,water=350.-.5*t,room=296.+.015*t,outdoor=285.+.12*t,
                    now=0.,soon=0.,people=0.,hour=1.) for t in range(10)]
    seq +=[observation(t,water=345.+.2*(t-10),room=293.+.2*(t-10),outdoor=274.+.5*t,
                    now=1.,soon=1.,people=1.,hour=1.) for t in range(10,20)]
    return seq

class ShadowTests(unittest.TestCase):
    def test_exact_v71_action_parity_and_prediction_available(self):
        with organizer(V71,"shadow_reference") as ref,organizer(SHADOW,"shadow_actual") as g:
            seq=fixture_sequence()+[observation(20,water=np.nan),observation(21,room=np.nan)]
            valid_count=0;forecasts=0
            for i,obs in enumerate(seq):
                old=call(ref,obs.copy(),i==0);actual=call(g,obs.copy(),i==0)
                for k in old:self.assertEqual(old[k].tobytes(),actual[k].tobytes())
                s=g[0]._policy.storage_safety;predictor=s._tank_predictor
                self.assertEqual(predictor.commit_calls,i+1)
                if predictor.last_feature is not None:valid_count+=1
                if predictor.last_forecast is not None:
                    forecasts+=1;q=predictor.last_forecast
                    self.assertFalse(q['supported']);self.assertFalse(q['qualified_for_control'])
                    self.assertIsNone(q['expected_actual_positive_delivered_coil_kwh'])
                    self.assertIsNone(q['expected_native_requested_valve_flow_hours'])
                    p=np.asarray(q['cdf_native_positive_request'])
                    self.assertTrue(np.all(np.diff(p)>=-1e-14) and np.all(p>=0.) and np.all(p<=1.))
                self.assertEqual(s.admission_model_hold_steps,0)
            self.assertGreater(valid_count,5);self.assertGreater(forecasts,2)
            print(f"shadow parity {len(seq)} decisions; valid frames {valid_count}, idle CDF forecasts {forecasts}")
            self.assertEqual(predictor.prediction_errors,0)
            self.assertFalse(predictor.report()['qualified_for_control'])
            self.assertTrue(predictor.report()['calibrated_for_prediction'])
            self.assertEqual(s.report()['tank_predictor_diagnostics']['artifact_sha256'],
              'fcd5bc4f72f83fad02cf6fc9e2d22cdbd0caf3abf503cc65ac6428dba6dc6386')

    def test_exact_feature_rows_match_passive_original_collector_hook(self):
        with organizer(V71,"shadow_hook_ref") as ref,organizer(SHADOW,"shadow_hook_actual") as g:
            m=ref[2]
            response_owner=m.AdaptiveMaterialZoneResponse
            pred_original=response_owner.predict;pr={};frames={}
            target_owner=next(k for k in m.AdaptiveBuildingActor.mro() if 'targets' in k.__dict__)
            target_original=target_owner.__dict__['targets']
            previous_count=math.nan;history=[];physical_obs=None
            feature_state=EnrichedTankFeatures(ROOM_FEATURES,GLOBAL_FEATURES)
            valid_matches=0
            def pred_hook(self,temperature,*,outdoor=None,skip_adapt=False):
                pr.clear();pr.update(capture_predict_inputs(self,skip_adapt))
                rr=pred_original(self,temperature,outdoor=outdoor,skip_adapt=skip_adapt)
                finish_prediction(pr,rr,len(self.gain));return rr
            def targets(self,baseline,now,soon,people):
                X,G=features_from_actor(self,baseline,physical_obs,now,soon,people,pr,previous_count,history,static_actor_mapping(self,baseline))
                low,high=target_original(self,baseline,now,soon,people)
                frames.clear();frames.update(X=X,G=G,low=np.asarray(low,float).copy(),high=np.asarray(high,float).copy())
                return low,high
            response_owner.predict=pred_hook;target_owner.targets=targets
            try:
                for i,obs in enumerate(fixture_sequence()):
                    physical_obs=obs.copy();frames.clear()
                    a=call(ref,obs.copy(),i==0);x=call(g,obs.copy(),i==0)
                    for k in a:self.assertEqual(a[k].tobytes(),x[k].tobytes())
                    ref_policy=ref[0]._policy
                    b=ref_policy.baseline
                    s=g[0]._policy.storage_safety
                    # Exact V71 in this synthetic sequence changes no tank
                    # commands; final action is the same selected native.
                    old=ref_policy.storage_safety.previous
                    self.assertIsNotNone(old);self.assertFalse(old['modified'])
                    self.assertTrue(frames)
                    X,G=frames['X'],frames['G'];valves=[z['valve'] for u in b.ahus for z in u['zones']]
                    rates=old['rates'];rise,fall=(math.nan,math.nan) if rates is None else rates
                    raw=np.asarray([b._value(physical_obs,b.fields.get('comfort_mode_now')),b._value(physical_obs,b.fields.get('comfort_mode_soon'))],np.float32)
                    f=feature_state.step(X,G,raw,len(b.ahus),native_continuous=a['continuous_action'],native_discrete=a['discrete_action'],
                     water_run_index=b.water_run,water_target_index=b.water_supply,water_pressure_index=b.water_pressure,valve_indices=valves,
                     low_K=frames['low'],high_K=frames['high'],reference_K=old['reference'],storage_gap_K=old['gap'],supported_rise_K_tick=rise,
                     supported_fall_K_tick=fall,public_morning=b.morning,public_evening=b.evening)
                    new=s._tank_predictor.last_feature
                    if f is None:self.assertIsNone(new)
                    else:
                        self.assertIsNotNone(new)
                        valid_matches+=1
                        self.assertTrue(np.array_equal(f,new,equal_nan=True),
                            f'Feature mismatch {i}: {np.flatnonzero(~((f==new)|(np.isnan(f)&np.isnan(new))))}')
                    previous_count=float(G[0]);history.append((a['continuous_action'].copy(),a['discrete_action'].copy()));history[:]=history[-2:]
                self.assertGreater(valid_matches,5)
                print(f"passive trained-feature parity {valid_matches}/{len(fixture_sequence())} rows")
            finally:
                response_owner.predict=pred_original;target_owner.targets=target_original

    def test_physical_tank_not_virtual_reference_during_native_held_state(self):
        # Fabricate a *previous* small V71 floor hold to exercise physical
        # and virtual lane extraction, never requesting learned activation.
        from tank_enriched_features import ENRICHED_FEATURE_NAMES
        with organizer(V71,"shadow_held_reference") as ref,organizer(SHADOW,"shadow_held_actual") as g:
            first=observation(0,water=310.5,room=296.,outdoor=275.,now=0.,soon=0.,people=0.,hour=1.)
            held=float(np.float32(310.+.0009765625))
            for gateway in (ref,g):
                call(gateway,first.copy(),True)
                policy=gateway[0]._policy;s=policy.storage_safety;a=policy.actor
                a.instant_boiler=False
                s.rise=[2.5]*3;s.fall=[.5]*3;s.rates=(2.5,.5)
                s.rate_bounds=((2.5-s.EPS,2.5+s.EPS),(.5-s.EPS,.5+s.EPS))
                s.previous=dict(actual=310.5,reference=310.5,issued=held,native=310.,gap=0.,modified=True,rates=s.rates)
                self.assertTrue(s.supports_stock(policy.baseline,a))
            next_obs=observation(1,water=held,room=293.,outdoor=275.,now=1.,soon=1.,people=1.,hour=1.)
            a=call(ref,next_obs.copy());x=call(g,next_obs.copy())
            for k in a:self.assertEqual(a[k].tobytes(),x[k].tobytes())
            policy=g[0]._policy;s=policy.storage_safety
            self.assertEqual(s.actual,held)
            self.assertEqual(s.reference,310.)
            self.assertEqual(policy.actor.ctx_tank,310.)
            f=s._tank_predictor.last_feature;self.assertIsNotNone(f)
            self.assertEqual(float(f[ENRICHED_FEATURE_NAMES.index("measured_tank_K")]),held)
            self.assertEqual(float(f[ENRICHED_FEATURE_NAMES.index("native_reference_tank_K")]),310.)
            self.assertEqual(float(f[ENRICHED_FEATURE_NAMES.index("native_current_storage_gap_K")]),held-310.)
            self.assertEqual(s.admission_model_hold_steps,0)
            self.assertEqual(s._tank_predictor.commit_calls,2)

    def test_rollback_discards_speculative_frame_then_commits_once(self):
        # Finite but invalid native room temperature triggers post-prepare
        # actor loss; a prior real held gap requires actual-lane redispatch.
        with organizer(V71,"shadow_rollback_reference") as ref,organizer(SHADOW,"shadow_rollback_actual") as g:
            first=observation(0,water=310.5,room=296.,outdoor=275.,now=0.,soon=0.,people=0.,hour=1.)
            held=float(np.float32(310.+.0009765625));actors=[]
            for gateway in (ref,g):
                call(gateway,first.copy(),True)
                policy=gateway[0]._policy;s=policy.storage_safety;a=policy.actor;actors.append(a)
                a.instant_boiler=False;s.rise=[2.5]*3;s.fall=[.5]*3;s.rates=(2.5,.5)
                s.rate_bounds=((2.5-s.EPS,2.5+s.EPS),(.5-s.EPS,.5+s.EPS))
                s.previous=dict(actual=310.5,reference=310.5,issued=held,native=310.,gap=0.,modified=True,rates=s.rates)
                self.assertTrue(s.supports_stock(policy.baseline,a))
            next_obs=observation(1,water=held,room=100.,outdoor=275.,now=1.,soon=1.,people=1.,hour=1.)
            outputs=[call(k,next_obs.copy()) for k in (ref,g)]
            for k in outputs[0]:self.assertEqual(outputs[0][k].tobytes(),outputs[1][k].tobytes())
            for gateway,old_actor in zip((ref,g),actors):
                policy=gateway[0]._policy;s=policy.storage_safety
                self.assertIsNot(policy.actor,old_actor)
                self.assertTrue(s.fault_latched)
                self.assertEqual(s.actual,s.reference)
            s=g[0]._policy.storage_safety;predictor=s._tank_predictor
            self.assertIsNone(g[0]._policy.actor._tank_causal_frame)
            self.assertIsNone(predictor.last_feature)
            self.assertIsNone(predictor.last_forecast)
            self.assertEqual(predictor.commit_calls,2)
            self.assertEqual(s.admission_model_hold_steps,0)

    def test_missing_geometry_abstains_without_changing_v71(self):
        # Original generic fixture intentionally lacks public floor/zone map.
        from test_learned_tank import call as missing_geometry_call
        with organizer(V71,"shadow_missing_reference") as ref,organizer(SHADOW,"shadow_missing_actual") as g:
            for i,obs in enumerate(fixture_sequence()[:6]):
                old=missing_geometry_call(ref,obs.copy(),i==0)
                actual=missing_geometry_call(g,obs.copy(),i==0)
                for k in old:self.assertEqual(old[k].tobytes(),actual[k].tobytes())
                s=g[0]._policy.storage_safety;predictor=s._tank_predictor
                self.assertIsNone(predictor.last_feature)
                self.assertIsNone(predictor.last_forecast)
                self.assertEqual(predictor.commit_calls,i+1)
                self.assertEqual(s.admission_model_hold_steps,0)
            self.assertEqual(predictor.invalid_frame_calls,6)

if __name__=="__main__":unittest.main(verbosity=2)
