"""Static and actual organizer PolicyAgent gateway tests; fictional obs only."""
import argparse
import ast
import contextlib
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
from causal_profile import v73_profile_mass
HERE=Path(__file__).resolve().parent
REPO=Path(os.environ['CO_AMAP_REPO'])
V72=Path(os.environ['V72_FIXTURE_NOTEBOOK'])
V73=HERE/'submission-nb - Version 73.ipynb'
DISABLED=HERE/'disabled.ipynb'

def metadata():
 return dict(n_continuous_action=9,n_discrete_action=2,temp_indices=[0],pressure_indices=[1,4],
  recirculation_indices=[2],water_indices=[3],comfort_temp_window=(294,297),eco_temp_window=(289,298),
  morning_start_hour=6,evening_start_hour=19,
  observation_field_names=['hod_cos_000','hod_sin_000','dow_cos_000','dow_sin_000',
    'ahs_ahu_1_outside_air_temperature_sensor','hws_supply_water_temperature_sensor','VAV_1_zone_air_temperature_sensor',
    'VAV_2_zone_air_temperature_sensor','comfort_mode_now','comfort_mode_soon','num_occupants'],
  ahu_zone_assignments={'ahu_1':['room_1','room_2']},
  zone_action_indices={'VAV_1':{'supply_air_damper_percentage_command':5,'reheat_valve_percentage_command':6},
  'VAV_2':{'supply_air_damper_percentage_command':7,'reheat_valve_percentage_command':8}})

def obs(t,water=350.,people=None,clock=True,room1=293.9,room2=295.,outdoor=290.):
    slot=t%288;weekday=(t//288)%7;hour=slot/12.
    h=2*np.pi*hour/24.;d=2*np.pi*weekday/7.
    if people is None:people=2. if 7.<=hour<17 else 0.
    now=float(6.<=hour<19.);soon=float(5.<=hour<18.)
    return np.array([np.cos(h) if clock else np.nan,np.sin(h),np.cos(d),np.sin(d),outdoor,water,room1,room2,now,soon,people],dtype=np.float32)

def action_space():return spaces.Dict({'continuous_action':spaces.Box(-1,1,shape=(9,),dtype=np.float32),
                                       'discrete_action':spaces.Box(0,1,shape=(2,),dtype=np.int32)})
@contextlib.contextmanager
def gateway(notebook,tag):
    got=[]
    class Server:
        def __init__(self,make_agent):self.agent=make_agent()
        def run(self):got.append(self.agent)
    mods={}
    for name,key,value in [('remote_game_drivers.gymnasium_remote_driver.remote_agent','RemoteAgent',object),
                           ('remote_game_drivers.hearth_integrations.gymnasium.gym_inference_server','GymInferenceServer',Server)]:
        m=types.ModuleType(name);setattr(m,key,value);mods[name]=m
    adapter=REPO/'Co_Kaggle/g8/competition_material/Data/kaggle_evaluation/smart_buildings_inference_server.py'
    spec=importlib.util.spec_from_file_location('_v73_adapter_'+tag,adapter)
    ship=importlib.util.module_from_spec(spec);pkg=types.ModuleType('kaggle_evaluation')
    pkg.smart_buildings_inference_server=ship;mod=types.ModuleType('_v73_fixture_'+tag)
    mods.update({spec.name:ship,pkg.__name__:pkg,mod.__name__:mod})
    with patch.dict(sys.modules,mods):
        spec.loader.exec_module(ship)
        for cell in json.loads(notebook.read_text())['cells']:
            if cell['cell_type']=='code':exec(compile(''.join(cell['source']),notebook.name,'exec'),mod.__dict__)
        assert len(got)==1 and isinstance(got[0],ship.PolicyAgent)
        yield got[0],ship,mod

def call(g,x,start=False):
    a=action_space();result=g[0].choose_action(a,x,{g[1].BUILDING_META_DATA:metadata()} if start else {})
    assert a.contains(result) and result['continuous_action'].dtype==np.float32 and result['discrete_action'].dtype==np.int32
    return result

def parity(a,b):
    for k in a:np.testing.assert_array_equal(a[k],b[k])

class PlannerTests(unittest.TestCase):
    def test_completed_day_only_and_readonly(self):
        def day(value,partial=False):
            p=np.empty((288,2,2),np.float32);p[:,:,0]=1.-value;p[:,:,1]=value
            h=np.full(288,1,np.int32);v=np.ones(288,bool)
            if partial:v[0]=False
            for z in (p,h,v):z.setflags(write=False)
            return p,h,v
        old=[day(.2),day(.8),day(.6)]
        self.assertIsNone(v73_profile_mass(old[:2]+[day(1.,True)],2,100))
        f,s=v73_profile_mass(old,2,100)
        self.assertEqual(s,3);np.testing.assert_allclose(f,.4,atol=1.e-7)
        self.assertIsNone(v73_profile_mass(old,2,275))
        self.assertIsNone(v73_profile_mass(old,2,0))
        self.assertTrue(all(not z.flags.writeable for d in old for z in d))

    def test_static_runtime_no_external_future_oracle_inputs(self):
        for name in ('planner_overlay.py','causal_profile.py'):
            tree=ast.parse((HERE/name).read_text())
            for n in ast.walk(tree):
                if isinstance(n,ast.Name):
                    self.assertNotIn(n.id,{'count_action','actual_future_occupancy','reward_info','read_csv','open','eval','exec'})
                if isinstance(n,ast.Attribute):
                    self.assertNotIn(n.attr,{'count_action','raw_labels','truth','step_sim','reward','load','read_text','read_bytes'})
                if isinstance(n,(ast.Import,ast.ImportFrom)):
                    used=[x.name for x in n.names]
                    self.assertTrue(set(used)<={'math','numpy'})

    def test_actual_gateway_cold_start_disabled_and_reset(self):
        with gateway(V72,'v72_cold') as a, gateway(V73,'v73_cold') as b, gateway(DISABLED,'disabled_cold') as d:
            for t in range(10):
                x=obs(t+72,people=2.,room1=294.3)
                aa=call(a,x.copy(),t==0);bb=call(b,x.copy(),t==0);cc=call(d,x.copy(),t==0)
                parity(aa,bb);parity(aa,cc)
                self.assertIsNone(b[0]._policy.get_planning_intent())
                actor=b[0]._policy.actor
                if actor._v72_history:
                    parity(dict(continuous_action=actor._v72_history[-1][0],discrete_action=actor._v72_history[-1][1]),bb)
            old=b[0]._policy
            for x in (obs(82,people=np.nan),obs(84,clock=False),obs(86),obs(86)):
                aa=call(a,x.copy());bb=call(b,x.copy());cc=call(d,x.copy())
                parity(aa,bb);parity(aa,cc);self.assertIsNone(b[0]._policy.get_planning_intent())
            call(b,obs(72),True);self.assertIsNot(old,b[0]._policy);self.assertIsNone(b[0]._policy.get_planning_intent())

    def test_soft_target_contract(self):
        with gateway(V73,'contract') as g:
            f=g[2]._v73_tighten_band
            a=types.SimpleNamespace(response=types.SimpleNamespace(gain=np.array([.5,.5])),tail_safe=True,
                                    _emergency_risk=lambda *a:(False,False))
            b=types.SimpleNamespace(comfort=(294.,297.))
            cur=np.array([293.8,295.]);idle=np.array([293.8,295.])
            lo=np.array([294.,294.]);hi=np.array([297.,297.])
            q,reason=f(a,b,slice(0,2),cur,idle,lo,hi,np.array([.5,1.]),True)
            self.assertEqual(reason,'tightened')
            np.testing.assert_allclose(q[0],[294.05,294.]);np.testing.assert_array_equal(q[1],hi)
            a._emergency_risk=lambda *a:(True,False)
            self.assertIsNone(f(a,b,slice(0,2),cur,idle,lo,hi,np.array([1.,1.]),True)[0])

    def test_no_dispatch_vacancy_or_emergency_reclassification(self):
        with gateway(V73,'boundary') as g:
            call(g,obs(72),True)
            policy=g[0]._policy;actor=policy.actor
            lo,hi=policy.baseline.comfort
            for sign in ('cold','hot'):
                with self.subTest(sign=sign):
                    cur=np.array([291.8 if sign=='cold' else 298.6,295.])
                    idle=np.array([293. if sign=='cold' else 298.,295.])
                    low=np.array([293.45,lo]);high=np.array([297.55,hi])
                    active=~((low<lo-.5)&(high>hi+.5))
                    self.assertEqual(actor._emergency_risk(cur,idle,active,lo,hi,True),(False,False))
                    self.assertTrue(actor._emergency_risk(cur,idle,np.ones(2,bool),lo,hi,True)[0])
                    q,why=g[2]._v73_tighten_band(actor,policy.baseline,slice(0,2),
                            cur,idle,low,high,np.array([1.,0.]),True)
                    self.assertIsNone(q);self.assertEqual(why,'target_contract')

    def test_gateway_optional_failure_on_action_changing_step(self):
        # On this fixed published synthetic fixture the first changed command
        # is at t=935. Before it, all three arms must see the same history.
        with gateway(V72,'native') as native,gateway(V73,'enabled') as enabled, \
                gateway(V73,'faulted') as faulted:
            water=350.
            for t in range(936):
                x=obs(t,water=water)
                v72=call(native,x.copy(),t==0)
                v73=call(enabled,x.copy(),t==0)
                if t==935:
                    self.assertTrue(any(not np.array_equal(v73[k],v72[k]) for k in v72))
                    with patch.object(faulted[2],'v73_profile_mass',side_effect=MemoryError):
                        chosen=call(faulted,x.copy())
                    self.assertIsNone(faulted[0]._policy.get_planning_intent())
                    self.assertEqual(faulted[0]._policy.actor._v73_planner_diag['planner_exception'],1)
                else:
                    parity(v72,v73)
                    chosen=call(faulted,x.copy(),t==0)
                parity(v72,chosen)
                water=330.+20.*float(v72['continuous_action'][3])

    def test_gateway_abstains_on_ambiguous_or_incomplete_room_maps(self):
        # The native parser permits aliases/drops missing sensors. V73 must
        # not give room-specific intent to a duplicate or incomplete map.
        for mode in ('duplicate_room','shared_actuator','missing_room_sensor'):
            meta=metadata()
            if mode=='duplicate_room':
                meta['ahu_zone_assignments']['ahu_1'][1]='room_1'
            elif mode=='shared_actuator':
                meta['zone_action_indices']['VAV_2']=meta['zone_action_indices']['VAV_1'].copy()
            else:
                meta['observation_field_names'][7]='unmapped_observation'
            with self.subTest(mode=mode),patch.dict(call.__globals__,{'metadata':lambda:meta}), \
                    gateway(V72,mode+'_72') as a,gateway(V73,mode+'_73') as b:
                water=350.
                for t in range(4*288):
                    x=obs(t,water=water)
                    old=call(a,x.copy(),t==0);new=call(b,x.copy(),t==0)
                    parity(old,new)
                    policy=b[0]._policy
                    self.assertIsNone(policy.get_planning_intent())
                    water=330.+20.*float(new['continuous_action'][3])
                self.assertGreater(policy.v73_planner_statistics.get('room_mapping',0),0)
                self.assertEqual(policy.v73_planner_statistics.get('supported_calls',0),0)

    def test_actual_causal_history_and_optional_fault_fallback(self):
        # Fictional public measurements only, chronologically observed
        # through actual organizer gateway. Tank sensor follows last command
        # (instant plant fixture); this is not physical simulator evaluation.
        with gateway(V73,'history') as g:
            water=350.;supported=0;active=0;first=None;injected=False
            for t in range(4*288):
                if supported and not injected:
                    with patch.object(g[2],'v73_profile_mass',side_effect=MemoryError('fictional optional profile failure')):
                        a=call(g,obs(t,water=water),t==0)
                    self.assertIsNone(g[0]._policy.get_planning_intent())
                    self.assertEqual(g[0]._policy.actor._v73_planner_diag.get('planner_exception'),1)
                    injected=True
                else:a=call(g,obs(t,water=water),t==0)
                policy=g[0]._policy;actor=policy.actor
                q=policy.get_planning_intent()
                if q is not None:
                    supported+=1
                    self.assertGreaterEqual(q['matching_complete_days'],3)
                    self.assertGreaterEqual(t,3*288)
                    if first is None:first=t
                    # Accessor defensive copy: changing returned array does not
                    # change selected actor diagnostics.
                    q['urgency'][:]=99.
                    self.assertTrue(np.all(policy.get_planning_intent()['urgency']<=1.))
                active+=int(actor._v73_planner_diag.get('active_target_rooms',0)+actor._v73_planner_diag.get('recovery_target_rooms',0)>0)
                if actor._v72_history:
                    parity(dict(continuous_action=actor._v72_history[-1][0],discrete_action=actor._v72_history[-1][1]),a)
                water=330.+20.*float(a['continuous_action'][3])
            self.assertGreater(supported,0)
            self.assertTrue(injected)
            self.assertGreater(active,0)  # a permanent no-op must fail here
            print('fictional gateway support',supported,'target steps',active,'first',first,flush=True)
            call(g,obs(4*288,water=water))
            self.assertIsNone(g[0]._policy.get_planning_intent())
            call(g,obs(4*288+2,water=water,people=np.nan))
            self.assertIsNone(g[0]._policy.get_planning_intent())
            call(g,obs(0),True)
            self.assertIsNone(g[0]._policy.get_planning_intent())
if __name__=='__main__':unittest.main(verbosity=2)
