"""Final complete diagnostic against original frozen actual native evidence."""
from pathlib import Path
import math,json,os,hashlib,csv,gzip,numpy as np
W=Path(__file__).parent
repo=Path(os.environ.get('CO_AMAP_ROOT','/tmp/v68-value-repo'))
old=Path(os.environ.get('V70_OLD_DENVER','/tmp/v70-release/Co_Kaggle/g8/rl/v70/benchmark/locked_panel_v1/case1/v68'))
a=json.loads((old/'receipt.json').read_text());z=json.loads((old/'terminal.json').read_text())
b=json.loads((W/'denver-8640/receipt.json').read_text())
assert a['scenario']==b['case']=='building_train_5/denver_3' and a['steps']==b['steps']==8640
assert a['start']==b['start'] and a['end']==b['end']
assert a['shadow_67']['all_steps_exact'] and a['shadow_67']['first_mismatch_zero_based'] is None
assert a['source_sha256']=='88d8446e7c6e91ad6fab7f4fd1851f2ba98203404bd299df70f18d099e5dd13e'
assert b['notebook_sha']=='69eee3aa33b3dd4d8e6f08dd969985b120d6deae8614c63235abf5442d9ac7d1'
assert a['occupancy_and_time_sha256']==b['occ'] and a['room_safety']['all']['occupied_room_steps']==b['occupied_roomsteps']
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
data=repo/'Co_Kaggle/g8/competition_material/Data'
assert b['cfg_sha']==a['input_sha256']['smart_buildings/training_scenarios/building_train_5/denver_3/config.gin']
assert all(sha(data/p)==h for p,h in a['input_sha256'].items())
core={str(p.relative_to(data)):sha(p) for p in sorted((data/'smart_buildings').rglob('*.py'))}
core_sha=hashlib.sha256(json.dumps(core,sort_keys=True).encode()).hexdigest()
assert core_sha==a['simulator_source_tree_sha256']
assert b['cmp_receipt_sha']==sha(old/'receipt.json') and z['receipt_sha256']==sha(old/'receipt.json')
native=np.array([a[k] for k in ('comfort','energy','carbon')]);new=np.array(b['weighted_parts'])
assert math.isclose(native.sum(),a['loss'],rel_tol=1e-7,abs_tol=1e-8) and math.isclose(new.sum(),b['loss'],rel_tol=1e-7,abs_tol=1e-8) # original benchmark decomposition tolerance ONLY; strict safety unchanged
def period(k):
 oldp=a['room_safety'][k]
 ar=[oldp[q] for q in ('cold','hot','worst_cold_K','worst_hot_K')]
 br=b['tail']['whole' if k=='all' else 'opening']
 return {'native':ar,'candidate':br,'nonregression':all(v<=u for u,v in zip(ar,br)),'exact':ar==br}
per={'full':period('all'),'opening':period('opening_hour')}
# Matching occupied-room hash implies rows have the same occupant exposure.
assert set(a['by_room'])==set(b['by_room'])
each={k:{'native':v[1:],'candidate':b['by_room'][k],'deltas':[y-x for x,y in zip(v[1:],b['by_room'][k])]} for k,v in a['by_room'].items()}
each_max=all(m['deltas'][2]<=0 and m['deltas'][3]<=0 for m in each.values())
each_count=all(m['deltas'][0]<=0 and m['deltas'][1]<=0 for m in each.values())
with gzip.open(old/'trace.csv.gz','rt') as f:x=list(csv.DictReader(f))
with (W/'denver-8640/trace.jsonl').open() as f:y=[json.loads(l) for l in f if l.endswith('\n')]
assert len(x)==len(y)==8640
assert all(v['utc_end']==r['stamp'] for v,r in zip(x,y))
assert sum(r['native_action_match'] for r in y)==b['original_action_matches']
exact_comfort=sum(float(v['comfort'])==r['weighted_parts'][0] and [float(v[k]) for k in ('cold','hot','worst_cold_K','worst_hot_K')]==r['rooms'] for v,r in zip(x,y))
room_targets={str(i):y[i]['target_rooms'] for i in [1011,4320]}
checks=dict(complete_paired_episode=True,local_single_case_loss_10pct=(b['loss']<=.9*a['loss']),weighted_energy_strictly_lower=new[1]<native[1],weighted_carbon_strictly_lower=new[2]<native[2],weighted_discomfort_no_higher=new[0]<=native[0],all_original_global_room_gates=all(v['nonregression'] for v in per.values()),all_room_peaks_nonregression=each_max,all_room_counts_nonregression=each_count,active_service_gap_none=b['actual_service_gap_steps']==0,unverified_gap_none=b['unverified_gap_steps']==0,no_inverse_fallback=b['inverse_compensation_steps']==0)
inv_native0=z['start']['sensible_inventory_kwh_above_294K'];inv_native1=z['end']['sensible_inventory_kwh_above_294K']
inventory={'start_exact':inv_native0==b['initial_inventory'],'end_exact':inv_native1==b['end_inventory'],'end_deltas':{k:b['end_inventory'][k]-v for k,v in inv_native1.items()}}
assert inventory['start_exact'];checks['ends_with_no_lower_tank_inventory']=inventory['end_deltas']['tank']>=0.
other=old.parent/'v70'/'receipt.json';o=json.loads(other.read_text());assert o['scenario']==a['scenario'] and o['steps']==8640
res=dict(scope='Complete originally failing Denver5 stock episode; exposed diagnostic, not new independent panel or leaderboard',steps=b['steps'],case=b['case'],native_loss=a['loss'],original_V70_loss=o['loss'],rejoin_loss=b['loss'],
 native_reconstructed_weighted_mean=float(native.sum()),native_recorded_reward_mean=a['loss'],native_decomposition_roundoff=float(native.sum()-a['loss']),candidate_reconstructed_weighted_mean=float(new.sum()),relative_weighted_sum_delta_pct=100*(new.sum()/native.sum()-1),relative_delta_pct_versus_native=100*(b['loss']/a['loss']-1),relative_delta_pct_versus_original_V70=100*(b['loss']/o['loss']-1),
 weighted_D_E_C_relative_pct=[100*(v/u-1) if u else None for u,v in zip(native,new)],native_raw_kWh=a['kwh'],rejoin_raw_kWh=b['meters'],raw_deltas_kWh={k:b['meters'][k]-v for k,v in a['kwh'].items()},
 native_action_matches=b['original_action_matches'],native_reward_matches=b['baseline_reward_matches'],per_step_exact_discomfort_and_tails=exact_comfort,
 all_room_metrics=each,room_periods=per,checks={k:bool(v) for k,v in checks.items()},terminal_inventory=inventory,target_rooms=room_targets,
 floor_steps=b['hold_steps'],rejoin_wait_steps=b['rejoin_wait_steps'],unverified_gaps=b['unverified_gap_steps'],active_gap_steps=b['actual_service_gap_steps'],inverse_fallback_steps=b['inverse_compensation_steps'],
 note='Original full native per-room opening maxima not archived, so supplementary per-room opening check is only directly established on the matched 4370-step prefix. Full original global opening-hour gate and every room full-horizon peak/count gate are evaluated. No fresh panel results.')
(W/'denver-full-comparison.json').write_text(json.dumps(res,indent=2,allow_nan=False)+'\n');print({k:v for k,v in res.items() if k!='all_room_metrics'})
