"""Actual organizer adapter with fictional gateway observations, no simulator or fit/acceptance labels.
For historical pilot/revised final notebook separately; fake model tests routing,
support/fallback/safety; real frozen model fixture proves executable inference only.
"""
import contextlib,importlib.util,json,math,os,sys,types,unittest
from pathlib import Path
from unittest.mock import patch
import numpy as np
from gymnasium import spaces
HERE=Path(__file__).resolve().parent
REPO=Path(os.environ['CO_AMAP_REPO']);NB=Path(os.environ['V72_FIXTURE_NOTEBOOK'])

def metadata():
 return dict(n_continuous_action=9,n_discrete_action=2,temp_indices=[0],pressure_indices=[1,4],recirculation_indices=[2],water_indices=[3],comfort_temp_window=(294,297),eco_temp_window=(289,298),morning_start_hour=6,evening_start_hour=19,observation_field_names=['hod_cos_000','hod_sin_000','dow_cos_000','dow_sin_000','ahs_ahu_1_outside_air_temperature_sensor','hws_supply_water_temperature_sensor','VAV_1_zone_air_temperature_sensor','VAV_2_zone_air_temperature_sensor','comfort_mode_now','comfort_mode_soon','num_occupants'],ahu_zone_assignments={'ahu_1':['room_1','room_2']},zone_action_indices={'VAV_1':{'supply_air_damper_percentage_command':5,'reheat_valve_percentage_command':6},'VAV_2':{'supply_air_damper_percentage_command':7,'reheat_valve_percentage_command':8}})

def obs(t=0,*,hour=10.,water=340.,clock=True,room1=295.,room2=295.,outdoor=293.,people=1.,now=1.,soon=1.):
 h,d=2*np.pi*(hour+t/12)/24,2*np.pi*2/7
 return np.array([np.cos(h) if clock else np.nan,np.sin(h),np.cos(d),np.sin(d),outdoor,water,room1,room2,now,soon,people],dtype=np.float32)

def action_space():return spaces.Dict({'continuous_action':spaces.Box(-1,1,shape=(9,),dtype=np.float32),'discrete_action':spaces.Box(0,1,shape=(2,),dtype=np.int32)})

@contextlib.contextmanager
def gateway(tag):
 got=[]
 class Server:
  def __init__(self,make_agent):self.agent=make_agent()
  def run(self):got.append(self.agent)
 mods={}
 for name,key,value in [('remote_game_drivers.gymnasium_remote_driver.remote_agent','RemoteAgent',object),('remote_game_drivers.hearth_integrations.gymnasium.gym_inference_server','GymInferenceServer',Server)]:
  m=types.ModuleType(name);setattr(m,key,value);mods[name]=m
 adapter=REPO/'Co_Kaggle/g8/competition_material/Data/kaggle_evaluation/smart_buildings_inference_server.py'
 spec=importlib.util.spec_from_file_location('_v72_adapter_'+tag,adapter);ship=importlib.util.module_from_spec(spec);pkg=types.ModuleType('kaggle_evaluation');pkg.smart_buildings_inference_server=ship;mod=types.ModuleType('_v72_fixture_'+tag);mods.update({spec.name:ship,pkg.__name__:pkg,mod.__name__:mod})
 with patch.dict(sys.modules,mods):
  spec.loader.exec_module(ship)
  for cell in json.loads(NB.read_text())['cells']:
   if cell['cell_type']=='code':exec(compile(''.join(cell['source']),NB.name,'exec'),mod.__dict__)
  assert len(got)==1 and isinstance(got[0],ship.PolicyAgent)
  yield got[0],ship,mod

def call(g,x,start=False):
 a=action_space();result=g[0].choose_action(a,x,{g[1].BUILDING_META_DATA:metadata()} if start else {})
 assert a.contains(result) and result['continuous_action'].dtype==np.float32 and result['discrete_action'].dtype==np.int32
 return result

class FakeDirect:
 """Fictional probabilities proving the route is direct, not a learned-model performance test."""
 def __init__(self,artifact):self.unsupported=False
 def reset(self):pass
 def step(self,X,G,raw_schedule=None):
  p=np.array([.99,.01]);return dict(supported=not self.unsupported,vacancy_now=p,vacancy_action=p,admission_score=p,threshold=.95,admit_vacant=np.array([True,False]),expected_count_now=np.array([0.,max(0.,float(G[0]))]),expected_count_action=np.array([0.,1.]),opening_probability=None)

class GatewayTests(unittest.TestCase):
 def test_direct_room_vacancy_before_old_seven_hour_gate(self):
  with gateway('direct') as g:
   g[2].V72Backend=FakeDirect
   for t in range(3):a=call(g,obs(t),t==0)
   actor=g[0]._policy.actor;last=actor._v72_last
   self.assertEqual(last['reason'],'learned_direct');self.assertEqual(last['vacant'].tolist(),[True,False]);self.assertIsNone(actor.departures)
   self.assertLess(actor.day_steps,84);self.assertLess(last['applied_low'][0],294.);self.assertGreaterEqual(last['applied_low'][1],294.)
   self.assertEqual(actor._v72_history[-1][0].tobytes(),a['continuous_action'].tobytes())
   self.assertEqual(actor._v72_history[-1][1].tobytes(),a['discrete_action'].tobytes())
 def test_gap_and_unsupported_abstain(self):
  with gateway('gaps') as g:
   g[2].V72Backend=FakeDirect
   for t in range(3):call(g,obs(t),t==0)
   call(g,obs(5));self.assertFalse(g[0]._policy.actor._v72_last['vacant'].any())
   for t in (6,7):call(g,obs(t))
   g[0]._policy.actor._v72_model.unsupported=True;call(g,obs(8));self.assertFalse(g[0]._policy.actor._v72_last['vacant'].any())
 def test_positive_count_overrides_off_schedule(self):
  with gateway('positive') as g:
   g[2].V72Backend=FakeDirect
   for t in range(3):call(g,obs(t,hour=20.,now=0.,soon=0.,people=1.),t==0)
   a=g[0]._policy.actor;self.assertTrue(a.ctx_now);self.assertFalse(a.ctx_eod_off);self.assertEqual(a._v72_last['vacant'].tolist(),[True,False]);self.assertIsNone(a.departures)
 def test_real_embedded_model_executable_and_scenario_reset(self):
  with gateway('frozen') as g:
   for t in range(5):call(g,obs(t),t==0)
   p=g[0]._policy;self.assertGreater(p.v72_diagnostics['learned_supported_steps'],0)
   self.assertIsNone(p.actor.departures);self.assertEqual(p.v72_diagnostics['decisions'],5)
   # Missing public count cannot create learned vacancy.
   call(g,obs(5,people=np.nan));last=p.actor._v72_last
   self.assertTrue(last is None or not last['vacant'].any())
   call(g,obs(0),True);self.assertIsNot(g[0]._policy,p);self.assertEqual(g[0]._policy.v72_diagnostics['decisions'],1)

if __name__=='__main__':unittest.main()
