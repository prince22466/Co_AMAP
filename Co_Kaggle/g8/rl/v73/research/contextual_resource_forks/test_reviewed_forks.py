"""Pure checks for direct pre-step storage and modeled delivered-airflow receipt."""
import unittest,types
import numpy as np
import reviewed_forks as R
class ReviewedTests(unittest.TestCase):
 def storage_fixture(self):
    raw=330.;act=np.array([.5],np.float32);issued=R.norm_native(act[0],310.,350.)
    prev=dict(actual=raw,reference=raw,native=issued,issued=issued,gap=0.,modified=False)
    s=types.SimpleNamespace(previous=prev,valid=True,fault_latched=False,outstanding_unverified=False)
    b=types.SimpleNamespace(fields={'hws_supply_water_temperature_sensor':0},water_supply=0,_value=lambda ob,i:ob[i])
    p=types.SimpleNamespace(storage_safety=s,baseline=b,actor=types.SimpleNamespace(ctx_tank=raw))
    return p,np.array([raw]),{'continuous_action':act,'discrete_action':np.array([0],np.int32)},{'step':57,'context':{'actual_tank_K':raw},'anchor_continuous_action':act.tolist()}
 def test_exact_storage_tie_and_actual_native_issued(self):
    p,ob,a,plan=self.storage_fixture();r=R.storage_tie(p,ob,a,plan);self.assertTrue(r['exact_storage_tie']);self.assertEqual(r['actual'],330.)
    for k,v in [('modified',True),('gap',.01),('reference',329.9),('native',339.),('issued',339.)]:
        p,ob,a,plan=self.storage_fixture();p.storage_safety.previous[k]=v
        with self.assertRaisesRegex(ValueError,'FORK_ABORT'):R.storage_tie(p,ob,a,plan)
    p,ob,a,plan=self.storage_fixture();p.storage_safety.previous=None
    with self.assertRaisesRegex(ValueError,'FORK_ABORT'):R.storage_tie(p,ob,a,plan)
    p,ob,a,plan=self.storage_fixture();p.actor.ctx_tank=329.
    with self.assertRaisesRegex(ValueError,'FORK_ABORT'):R.storage_tie(p,ob,a,plan)
 def test_oa_nondecrease_requires_correct_actual_mapping(self):
    groups=[dict(ahu_ordinal=0,ahu_id='a',room_names=['a1','a2'],recirc_index=0,run_index=0,recirc_cap=.7,applied_recirculation=.25,
            actual_run_status=1,expected_clipped_recirculation=.25,device_metadata_validated=True),
            dict(ahu_ordinal=1,ahu_id='b',room_names=['b1'],recirc_index=1,run_index=1,recirc_cap=.7,applied_recirculation=.6,
            actual_run_status=0,expected_clipped_recirculation=.6,device_metadata_validated=True)]
    x={'continuous_action':np.array([0.,.2],np.float32),'discrete_action':np.array([1,0],np.int32)}
    y={'continuous_action':np.array([-.5,.2],np.float32),'discrete_action':np.array([1,0],np.int32)}
    # Exact simulator protobuf f32 rounding of normalized .2.
    rec=R.norm_native(y['continuous_action'][1])
    groups[1]['applied_recirculation']=rec;groups[1]['expected_clipped_recirculation']=rec
    r=R.delivered_outdoor_air([.2,.2,.1],[.14,.14,.01],['a1','a2','b1'],groups,x,y,57)
    self.assertTrue(r['all_room_model_delivered_OA_nondecrease'])
    self.assertEqual(r['rooms']['b1']['fork_model_delivered_OA_m3s'],0.)
    r=R.delivered_outdoor_air([.2,.2,.1],[.12,.14,.01],['a1','a2','b1'],groups,x,y,57)
    self.assertFalse(r['all_room_model_delivered_OA_nondecrease'])
    groups[0]['applied_recirculation']=.24
    with self.assertRaises(ValueError):R.delivered_outdoor_air([.2,.2,.1],[.14,.14,.01],['a1','a2','b1'],groups,x,y,57)
 def test_frozen_plan_field_allowlist(self):
    p=R.M.read(R.HERE/'actual-anchor-run/fork-plan.json');q=R.validate_plans(p);self.assertEqual(len(q),5)
    import copy
    z=copy.deepcopy(p);z['plans'][0]['future_reward']=1.
    with self.assertRaises(ValueError):R.validate_plans(z)
    z=copy.deepcopy(p);z['plans'][0]['prefix_obs_sha256'].pop()
    with self.assertRaises(ValueError):R.validate_plans(z)
 def test_source_backed_anchor_proof(self):
    D=R.HERE/'actual-anchor-run';P=R.M.read(D/'fork-plan.json')
    for x in P['plans']:
        r=R.C.load_receipt(D/'anchors'/x['case'])
        ev=next(e for e in R.C.diag(r)['events'] if e['step']==x['step'] and e['ahu']==x['ahu'])
        self.assertEqual(R.anchor_guard_support(r,ev,x)['previous_or_current_modified_event_count'],0)
        import copy
        z=copy.deepcopy(r);z['storage_verified_emitted_command_ticks']-=1
        with self.assertRaises(ValueError):R.anchor_guard_support(z,ev,x)
if __name__=='__main__':unittest.main()
