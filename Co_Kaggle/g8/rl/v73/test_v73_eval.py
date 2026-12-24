"""Synthetic V73 evaluator tests; no role-view paths, simulator or labels read."""
import unittest,copy
from pathlib import Path
from types import SimpleNamespace
import numpy as np,pandas as pd
import v73_eval as E
import v73_metrics as M


def receipt(variant='v71'):
    tail=M.tail_empty();tail['occupied_room_steps']=1;tail['occupied_person_steps']=1.;tail['worst_cold_K']=.25;tail['degree_minutes']=1.25
    return {'scenario':'fit1','split':'train','variant':variant,'steps':144,'configured_steps':1152,'full_episode':False,'building_group':'g','weather_group':'w','climate_group':'c','seed':1,'occupancy_seed':2,'convection_seed':3,'role_view_sha256':'view','run_lock_sha256':'a'*64,'evaluator_source_sha256':{'fixture':'source'},'source_sha256':E.V71_SHA if variant=='v71' else 'v73sha','theta_sha256':None if variant=='v71' else 'theta','config_sha256':'cfg','input_sha256':{'same':'x'},'building_metadata_digest':'meta','start':'t0','end':'t1','actual_observation_occupancy_normalizer':0.,'current_room_occupancy_and_time_sha256':'c','occupancy_and_time_sha256':'o','actual_room_label_overlap_t_plus2_checks':142,'action_step_sha256':['same']*144,'reward_sha256':'reward','opening_windows':[],'room_tail':copy.deepcopy(tail),'opening_tail':M.tail_empty(),'by_room':{'r':copy.deepcopy(tail)},'opening_by_room':{},'v71_storage_guard_report':{'fault_latched':False,'unverified_steps':0,'outstanding_unverified':False},'loss':1.,'energy':.4,'carbon':.4,'comfort':.2,'total_raw_kwh':1.}

class TestV73Evaluator(unittest.TestCase):
    def test_strict_no_tolerance_tail(self):
        b=receipt();c=receipt('v73');c['action_step_sha256'][-1]='diff';c.update(loss=.8,energy=.3,carbon=.3);good=E.compare_pair(c,b,expected_lock_sha='a'*64);self.assertEqual(good['changed_gateway_actions'],1);self.assertTrue(good['candidate_strict_paired_gate'])
        c['room_tail']['worst_cold_K']+=1e-12;z=E.compare_pair(c,b,expected_lock_sha='a'*64);self.assertFalse(z['candidate_strict_paired_gate']);self.assertEqual(z['strict_tail_failures'][0]['metric'],'worst_cold_K')
    def test_zero_heads_exact_identity_not_promotion(self):
        b=receipt();c=receipt('v73');r=E.compare_pair(c,b,expected_lock_sha='a'*64);self.assertTrue(r['exact_action_reward_room_storage_parity']);self.assertFalse(r['candidate_strict_paired_gate'])
        c['current_room_occupancy_and_time_sha256']='changed objective episode'
        with self.assertRaises(ValueError):E.compare_pair(c,b,expected_lock_sha='a'*64)
    def test_storage_command_exact(self):
        s=SimpleNamespace(previous={'actual':330.,'reference':330.,'native':330.,'issued':330.,'gap':0.,'modified':False});policy=SimpleNamespace(storage_safety=s);b=SimpleNamespace(fields={'hws_supply_water_temperature_sensor':0},water_supply=0,_value=lambda o,i:o[i]);a={'continuous_action':np.array([0],np.float32)}
        self.assertTrue(E.storage_snapshot(policy,b,np.array([330.]),a)['recorded']);a['continuous_action'][0]=.5
        with self.assertRaises(ValueError):E.storage_snapshot(policy,b,np.array([330.]),a)
    def test_role_old_digest_rejected_before_path_access(self):
        with self.assertRaises(ValueError):E.role_view(Path('/nonexistent/never_open'), '0'*64,'train')
    def test_passive_getter_restored(self):
        class Occ:
            def average_zone_occupancy(self,z,t1,t2):return {'r1':1.,'r2':0.}[z]
        class Building:
            def __init__(self):self.current_timestamp=pd.Timestamp('2023-01-01T06:00:00Z');self.occupancy=Occ();self.simulator=SimpleNamespace(_occupancy=self.occupancy)
            @property
            def num_occupants(self):return int(sum(self.occupancy.average_zone_occupancy(z,self.current_timestamp-pd.Timedelta(minutes=5),self.current_timestamp) for z in ('r1','r2')))
        b=Building();orig=Building.num_occupants;env=SimpleNamespace(building=b)
        with E.PassiveOccupancy(env,['r1','r2']) as s:
            self.assertEqual(b.num_occupants,1);self.assertEqual(s.saved['labels'],{'r1':1.,'r2':0.})
        self.assertIs(Building.num_occupants,orig);self.assertEqual(b.num_occupants,1)
    def test_reward_capture_repeated_scalar(self):
        buf=[];r=E.capture_reward(lambda x:(x,x+1),buf)
        for k in range(3):self.assertEqual(r(k),(k,k+1));self.assertEqual(buf.pop(),(k,k+1))
    def test_prefix_panel_no_regressions_and_no_leakage(self):
        b=receipt();c=receipt('v73');c['action_step_sha256'][10]='changed';c.update(loss=.8,energy=.3,carbon=.3);lock={'format':'v73-closed-loop-run-lock-v1','phase':'train','permitted_case_ids':['fit1'],'theta_sha256':None,'notebook_sha256':{'v71':E.V71_SHA,'v73':'v73sha'},'view_sha256':'view','source_sha256':{'fixture':'source'},'min_relative_loss_reduction':.1};r=E.compare_panel([c],[b],lock,expected_lock_sha='a'*64);self.assertTrue(r['panel_strict_gate']);self.assertFalse(r['full_episode_panel']);c['v71_storage_guard_report']['fault_latched']=True;self.assertFalse(E.compare_panel([c],[b],lock,expected_lock_sha='a'*64)['panel_strict_gate'])
        with self.assertRaises(ValueError):E.compare_panel([c],[b],lock,expected_lock_sha='b'*64)
    def test_diagnostics_safe_serialization(self):
        data=E.safe_json({'x':np.float64(np.nan),'a':np.array([1.,2.]),'b':np.bool_(True)});self.assertEqual(data,{'x':None,'a':[1.,2.],'b':True})
if __name__=='__main__':unittest.main()
