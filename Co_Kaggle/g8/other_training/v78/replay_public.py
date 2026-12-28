"""Bounded paired callback check. Reads only public request packets and submitted commands.

Point --repo at a checkout containing the competition Data directory. The
simulator is used to build static gateway metadata, never advanced for scores.
"""
import argparse
import collections
import hashlib
import json
import os
from pathlib import Path
import random
import sys
import time
import numpy as np


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--repo', required=True, type=Path)
    p.add_argument('--v76', required=True, type=Path)
    p.add_argument('--v78', required=True, type=Path)
    p.add_argument('--io', required=True,type=Path, help='public agent_io only')
    p.add_argument('--steps',type=int,default=950)
    p.add_argument('--live-first',action='store_true',help='stop at first real candidate command change on matched input')
    p.add_argument('--without-diagnostic-globals',action='store_true',
                   help='hosted regression: remove both optional V77 diagnostic globals, requiring --live-first')
    p.add_argument('--case',default='building_train_8/singapore_7')
    p.add_argument('--test-storage-fault-step',type=int,default=None,
                   help='fixture only: inject the same native storage fault latch in both callbacks at this step')
    a = p.parse_args()
    assert 1 <= a.steps <= 1200
    if a.without_diagnostic_globals and not a.live_first:
        p.error('--without-diagnostic-globals requires --live-first')
    if a.test_storage_fault_step is not None:
        assert 0 <= a.test_storage_fault_step < a.steps
    io, repo, v76, v78 = (x.resolve() for x in (a.io,a.repo,a.v76,a.v78))
    contract = json.loads((io/'contract.json').read_text())
    assert not contract['reward_feedback']
    data = repo/'Co_Kaggle/g8/competition_material/Data'
    cfg = data/'smart_buildings/training_scenarios'/a.case/'config.gin'
    os.chdir(data);sys.path[:0] = [str(data),str(repo)]
    from Co_Kaggle.g8.rl.common.simulator import load_controller, validate_action
    from smart_buildings.evaluate import create_building_meta_data, load_hybrid_environment
    random.seed(184271); np.random.seed(184271)
    env = load_hybrid_environment(cfg)
    try:
        env.metrics_path = None
        env._occupancy_normalization_constant = 125.
        meta = create_building_meta_data(env,cfg.parent); spec = env.action_spec()
        policies = [load_controller(n,path=src)(meta,spec) for n,src in [(76,v76),(78,v78)]]
        glob = policies[1].get_action.__globals__
        glob['V77_SHADOW']=not a.live_first
        proxy=collections.defaultdict(list)
        def record_menu(label, kwh, hot):
            if label=='native':record_menu.ref=(kwh,hot)
            err=record_menu.ref
            proxy[label].append((float(kwh-err[0]),float(hot-err[1])))
        glob['V77_AUDIT']=record_menu
        if a.without_diagnostic_globals:
            glob.pop('V77_AUDIT',None)
            glob.pop('V77_SHADOW',None)
        ms = [[],[]]; counters=collections.Counter(); action_steps=[]
        action_hashes = [hashlib.sha256(),hashlib.sha256()]
        donor_days = 0; bias_frames=0; changed_fields=[]
        for step in range(a.steps):
            pkt = json.loads((io/'readings'/f'{step:05d}.json').read_text())
            obs = np.array(pkt['readings_normalized'],np.float32)
            expected = json.loads((io/'history'/f'{step:05d}.json').read_text())['applied_normalized']
            if step == a.test_storage_fault_step:
                for pol in policies:
                    pol.storage_safety.fault_latched = True
            outputs = [None,None]
            for i in ((0,1) if step%2==0 else (1,0)):
                t = time.perf_counter_ns()
                act = policies[i].get_action(obs)
                ms[i].append((time.perf_counter_ns()-t)*1e-6)
                outputs[i]=validate_action(act,spec)
                # Same fixed dtype/order across policies, one digest per command stream.
                action_hashes[i].update(np.asarray(outputs[i]['continuous_action'],dtype='<f4').tobytes())
                action_hashes[i].update(np.asarray(outputs[i]['discrete_action'],dtype='<i4').tobytes())
            assert all(np.array_equal(outputs[0][k],expected[k]) for k in expected), ('archive mismatch',step)
            identical = all(np.array_equal(outputs[0][k],outputs[1][k]) for k in expected)
            if not identical:
                assert a.live_first and np.array_equal(outputs[0]['discrete_action'],outputs[1]['discrete_action'])
                idx=np.flatnonzero(outputs[0]['continuous_action']!=outputs[1]['continuous_action'])
                changed_fields=[contract['actions']['continuous'][j]['command'] for j in idx]
                assert changed_fields and all('damper' in name for name in changed_fields)
            h = policies[1].actor._v77_history
            donor_days = max(donor_days,len(h.days[int((h.last//288)>=5)])) if h.last is not None else donor_days
            bias_frames += int(h.forecast is not None)
            changes = {k:v for k,v in policies[1].actor._v73_planner_diag.items() if k.startswith('v77_') and v}
            if changes:
                counters.update(changes); action_steps.append(step)
            if not identical: break
        print(json.dumps({'scenario':a.case,'paired_public_calls':step+1,'mode':'live_to_first_change' if a.live_first else 'shadow',
            'v76_matches_all_archived_commands':True,'native_identical_before_first_change':True,'changed_continuous_dampers_at_last_step':len(changed_fields),
            'completed_same_kind_donor_days_max':donor_days,'frames_with_positive_learned_bias':bias_frames,
            'distinct_steps_with_eligible_proposals':len(action_steps),'eligible_AHU_proposals':dict(counters),
            'first_eligible_step':min(action_steps,default=None),
            'menu_proxy_contrasts_not_measured':{k:{'evaluations':len(rows),
                'mean_first_interval_dry_AHU_electric_kWh_difference':float(np.mean(rows,axis=0)[0]),
                'mean_worst_hot_K_difference_over_three_intervals':float(np.mean(rows,axis=0)[1])}
                for k,rows in proxy.items()},'physical_simulator_steps':0,'fixture_storage_fault_at_request':a.test_storage_fault_step,
            'fixture_diagnostic_globals_removed':a.without_diagnostic_globals,
            'gateway_command_stream_sha256':[h.hexdigest() for h in action_hashes],
            'median_callback_ms':[round(float(np.median(v)),3) for v in ms],
            'mean_callback_ms':[round(float(np.mean(v)),3) for v in ms],
            'p95_callback_ms':[round(float(np.percentile(v,95)),3) for v in ms],
            'v76_sha256':hashlib.sha256(v76.read_bytes()).hexdigest(),
            'candidate_sha256':hashlib.sha256(v78.read_bytes()).hexdigest()},indent=2))
    finally:
        if hasattr(env,'close'):env.close()


if __name__ == '__main__':
    main()
