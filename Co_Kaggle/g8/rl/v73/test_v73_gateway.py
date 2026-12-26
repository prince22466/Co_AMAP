"""Pure organizer-gateway fixture tests, no simulation/private measurements.

Execute the actual standalone notebook cells and supplied PolicyAgent, mocking
only transport.  The nonzero model heads below are test excitations, not
trained weights or proposed deployment settings.
"""
from __future__ import annotations
import contextlib
import copy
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

import v73_model as model
from build_v73 import PARENT_SHA, build_notebook

HERE=Path(__file__).resolve().parent
PARENT=Path(os.environ.get('V73_PARENT','../../submissions/submission-nb - Version 71.ipynb'))
V73=Path(os.environ.get('V73_TEMPLATE',str(HERE/'v73-corrected-template.ipynb')))
REPO=Path(os.environ.get('CO_AMAP_ROOT','../../../..'))


def metadata():
    return dict(n_continuous_action=7,n_discrete_action=2,
        temp_indices=[0],pressure_indices=[1,4],recirculation_indices=[2],water_indices=[3],
        comfort_temp_window=(294,297),eco_temp_window=(289,298),morning_start_hour=6,evening_start_hour=19,
        observation_field_names=['hod_cos_000','hod_sin_000','dow_cos_000','dow_sin_000',
            'ahs_ahu_1_outside_air_temperature_sensor','hws_supply_water_temperature_sensor',
            'VAV_1_zone_air_temperature_sensor','comfort_mode_now','comfort_mode_soon','num_occupants'],
        action_normalization_metadata={k:dict(min_native_value=lo,max_native_value=hi,min_normalized_value=-1.,max_normalized_value=1.) for k,lo,hi in (
            ('supply_water_temperature_setpoint',310.,350.),('differential_pressure_setpoint',0.,20.),
            ('reheat_valve_percentage_command',0.,1.),('supply_air_damper_percentage_command',0.,1.),
            ('ahu_1_supply_air_temperature_setpoint',285.,305.))},
        ahu_zone_assignments={'ahu_1':['room_1']},
        zone_action_indices={'VAV_1':{'supply_air_damper_percentage_command':5,'reheat_valve_percentage_command':6}})


def action_space():
    return spaces.Dict({'continuous_action':spaces.Box(-1,1,shape=(7,),dtype=np.float32),
                        'discrete_action':spaces.Box(0,1,shape=(2,),dtype=np.int32)})


def obs(t=0,*,tank=350.,room=296.,outside=305.,hour=10.,now=1.,soon=1.,count=1.,clock=True):
    a=2*np.pi*(hour+t/12.)/24.;d=2*np.pi*2/7.
    return np.array([np.cos(a) if clock else np.nan,np.sin(a),np.cos(d),np.sin(d),outside,tank,room,now,soon,count],dtype=np.float32)


@contextlib.contextmanager
def gateway(notebook,tag):
    captured=[]
    class Transport:
        def __init__(self,make_agent):self.agent=make_agent()
        def run(self):captured.append(self.agent)
    modules={}
    for n,key,value in [('remote_game_drivers.gymnasium_remote_driver.remote_agent','RemoteAgent',object),
                        ('remote_game_drivers.hearth_integrations.gymnasium.gym_inference_server','GymInferenceServer',Transport)]:
        mod=types.ModuleType(n);setattr(mod,key,value);modules[n]=mod
    f=REPO/'Co_Kaggle/g8/competition_material/Data/kaggle_evaluation/smart_buildings_inference_server.py'
    spec=importlib.util.spec_from_file_location('_v73_organizer_'+tag,f);server=importlib.util.module_from_spec(spec)
    pkg=types.ModuleType('kaggle_evaluation');pkg.smart_buildings_inference_server=server
    ns=types.ModuleType('_v73_notebook_'+tag)
    modules.update({spec.name:server,pkg.__name__:pkg,ns.__name__:ns})
    with patch.dict(sys.modules,modules):
        spec.loader.exec_module(server)
        for c in json.loads(notebook.read_bytes())['cells']:
            if c['cell_type']=='code':exec(compile(''.join(c['source']),notebook.name,'exec'),ns.__dict__)
        if len(captured)!=1 or not isinstance(captured[0],server.PolicyAgent):raise AssertionError('standalone notebook not launched by official adapter')
        yield captured[0],server,ns


def call(g,o,new=False):
    a=action_space();result=g[0].choose_action(a,o,{g[1].BUILDING_META_DATA:metadata()} if new else {})
    if not a.contains(result) or result['continuous_action'].dtype!=np.float32 or result['discrete_action'].dtype!=np.int32:
        raise AssertionError('illegal gateway action')
    return result


def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()


class GatewayTests(unittest.TestCase):
    def test_exact_parent_prefix_and_entrypoint(self):
        a=json.loads(PARENT.read_bytes());b=json.loads(V73.read_bytes())
        self.assertEqual(sha(PARENT),PARENT_SHA)
        self.assertTrue(''.join(b['cells'][1]['source']).startswith(''.join(a['cells'][1]['source'])))
        self.assertEqual(a['cells'][2],b['cells'][2])
        self.assertIn('Version 73',''.join(b['cells'][0]['source']))

    def test_zero_heads_exact_native_through_organizer_two_resets(self):
        seq=[obs(t,tank=350.-.5*t,room=293.+.17*t,outside=270.+2*t) for t in range(16)]
        seq.extend([obs(16,tank=np.nan),obs(17,room=np.nan),obs(18,clock=False),obs(19,tank=318.,outside=310.)])
        with gateway(PARENT,'native') as a, gateway(V73,'zero') as b:
            for run in range(2):
                for i,x in enumerate(seq):
                    aa=call(a,x.copy(),i==0);bb=call(b,x.copy(),i==0)
                    for k in aa:self.assertEqual(aa[k].tobytes(),bb[k].tobytes())
                    self.assertFalse(b[0]._policy.actor._v73_active)
                self.assertEqual(a[0]._policy.storage_safety.report(),b[0]._policy.storage_safety.report())

    def test_nonzero_fixture_has_causal_context_and_legal_actions(self):
        # Test-only excitation. Not a fixed or trained deployment policy.
        theta=model.initial_theta(3).copy()
        theta[model.PARAM_SLICES['room_head.b']]=[0.,-1.]
        theta[model.PARAM_SLICES['ahu_head.b']]=[.7,.3,.2,.3,.1]
        theta[model.PARAM_SLICES['plant_head.b']]=[.2,.3,.2,.3,.1]
        with gateway(PARENT,'native_nonzero') as a, gateway(V73,'nonzero') as b:
            model.set_controller_weights(b[2].TransferPolicy,theta,enabled=True)
            n_diff=0
            for i in range(24):
                x=obs(i,room=297.2,outside=310.,tank=350.)
                aa=call(a,x.copy(),i==0);bb=call(b,x.copy(),i==0)
                n_diff+=int(any(aa[k].tobytes()!=bb[k].tobytes() for k in aa))
            policy=b[0]._policy; actor=policy.actor
            self.assertTrue(actor._v73_active)
            self.assertGreater(policy.v73_statistics['supported_calls'],0)
            self.assertGreater(policy.v73_statistics['target_rooms'],0)
            self.assertGreater(n_diff,0)
            print(f"technical nonzero excitation changed {n_diff}/24 legal gateway commands (not trained performance)")
            np.testing.assert_array_equal(actor._v73_previous_action[0],bb['continuous_action'])
            np.testing.assert_array_equal(actor._v73_previous_action[1],bb['discrete_action'])
            # Weights captured once, changing module template doesn't mutate
            # an already constructed actor (including V71 rollback snapshots).
            model.set_controller_weights(b[2].TransferPolicy,model.initial_theta(),enabled=True)
            np.testing.assert_array_equal(actor._v73_theta,theta)
            self.assertTrue(actor._v73_active)
            # Reproduce V71's exact mutable-actor rollback copy shape.
            clone=copy.deepcopy(actor,memo={id(policy.baseline):policy.baseline,id(policy.building_meta_data):policy.building_meta_data,id(policy.action_spec):policy.action_spec,**{id(u):u for u in policy.baseline.ahus}})
            policy.actor=clone
            call(b,obs(24,room=297.2,outside=310.,tank=350.))
            self.assertFalse(policy.actor._v73_theta.flags.writeable)
            np.testing.assert_array_equal(policy.actor._v73_theta,theta)
            call(b,obs(0),True)
            self.assertFalse(b[0]._policy.actor._v73_active)

    def test_storage_gap_abstains_before_feature_inference(self):
        theta=model.initial_theta(9).copy(); theta[model.PARAM_SLICES['room_head.b']]=[.4,-.4]
        with gateway(V73,'gap') as g:
            model.set_controller_weights(g[2].TransferPolicy,theta,enabled=True)
            call(g,obs(0),True);call(g,obs(1))
            a=g[0]._policy.actor;b=g[0]._policy.baseline
            a._v73_raw_tank=330.;a.ctx_tank=320.;a._v73_this={}
            # Native target method remains valid, but V73 must not use a
            # model context built on an internally virtualized tank.
            with patch.object(a,'_v73_features',side_effect=AssertionError('model called during storage difference')):
                lo,hi=a.targets(b,True,True,1.)
            self.assertIsNone(a._v73_predictions)
            self.assertEqual(a._v73_this.get('storage_gap_abstention'),1)
            self.assertTrue(np.all(lo<=hi))

    def test_resource_physics_mask_requested_oa_and_plant(self):
        with gateway(V73,'mask') as g:
            a=types.SimpleNamespace(AIR=1.2*1.006*2*math.sqrt(.1), AIR_RHO_CP=1.2*1.006,
                WATER=1000*4.18*.108*math.sqrt(20)/3600, DISCHARGE=308.15,
                hvac_id=types.SimpleNamespace(min_peak=1.,min_damper=.1,max_recirc=.7),
                _v73_raw_tank=350.,ctx_tank=350.)
            run=np.array([True,True]);sat=np.array([295.,295.]);rec=np.array([.7,.5]);peak=np.array([2.,1.])
            air=np.array([[1.2*a.AIR],[.8*a.AIR]]);val=np.zeros((2,1));x=np.array([295.]);g1=np.array([.1]);w=np.ones(1);sig=np.array([.02])
            check=g[2]._v73_same_step_safe
            args=(a,run,sat,rec,peak,air,val,x,x,g1,w,290.,294.,297.,0,1,20.,sig)
            self.assertTrue(check(*args))
            bad=list(args);bad[3]=np.array([.7,.7]);self.assertFalse(check(*bad)) # lower outside air
            bad=list(args);bad[6]=np.array([[0.],[.1]]);self.assertFalse(check(*bad)) # changed water max
            bad=list(args);bad[1]=np.array([True,False]);self.assertFalse(check(*bad)) # shutoff
            a.ctx_tank=349.;self.assertFalse(check(*args)) # actual virtual gap

if __name__=='__main__':unittest.main()
