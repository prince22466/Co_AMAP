"""Actual organizer PolicyAgent gateway fixture; fictional public observations only."""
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
HERE=Path(__file__).resolve().parent
REPO=Path(os.environ['CO_AMAP_REPO'])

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
