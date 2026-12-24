"""Reconcile counterfactual first retention suppression with both exact source traces."""
import json
from pathlib import Path
from statistics import mean
from analyze import rows,retained
HERE=Path(__file__).resolve().parent

base=rows(HERE/'physical68/rows.jsonl')
stock=rows(HERE/'physical70/rows.jsonl')
repair=rows(HERE/'suppress658_851/rows.jsonl')
match_doc=json.loads((HERE/'suppress658_851/receipt.json').read_text())
N=match_doc['steps']; assert N==1150 and len(base)>=N and len(stock)>=N and len(repair)==N
dataset={}
for kind,rs in [('stock68',base[:N]),('original70',stock[:N]),('suppress_first_spell_diagnostic',repair)]:
    result={k:mean(r['parts'][k] for r in rs) for k in ('energy','carbon','comfort')}
    result.update(loss=sum(result.values()))
    result['room70_peak_K']=max(max(0.,r['actual_room']['room_70']['K']-r['actual_room']['room_70']['hi']) for r in rs if r['actual_room']['room_70']['n']>0)
    result['room58_cold_peak_K']=max(max(0.,r['actual_room']['room_58']['lo']-r['actual_room']['room_58']['K']) for r in rs if r['actual_room']['room_58']['n']>0)
    result['peak_step1011']={s:rs[1011]['actual_room']['room_70'][s] for s in ('K','n','lo','hi','reheat_W','delivered_air_W','air_m3_s','actual_supply_K')}
    result['first_service_step863']={s:rs[863]['actual_room']['room_58'][s] for s in ('K','reheat_W','actual_input_coil_water_K','water_m3_s','valve_setting','air_m3_s','actual_supply_K')}
    result['first_service_step863'].update(tank_before_K=rs[863]['tank_before_K'],tank_after_K=rs[863]['tank_after_K'])
    dataset[kind]=result
assert all(x['actual_room'][r]['n']==y['actual_room'][r]['n']==z['actual_room'][r]['n'] for x,y,z in zip(base[:N],stock[:N],repair) for r in ('room_58','room_70'))
assert all(repair[i]['matches_action68'] and repair[i]['matches_reward68'] for i in range(979))
assert all(repair[i]['actual_room']['room_70']['K']==base[i]['actual_room']['room_70']['K'] for i in range(979,1012))
print(json.dumps({'scope':'Causal intervention on former holdout now diagnostic; hard-coded step range NOT a deployable policy or performance claim.',
                  'matched_prefix_before_action_intervention':658,'restored_to_stock_through_step':978,
                  'first_post_intervention_non_stock_action':979,'step_count':N,'same_occupancy_target_rooms':True,
                  'suppressed_original_spells':[[658,851]],'actual_suppressed_steps':match_doc['counters']['overrides_suppressed'],
                  'exact_stock_room70_temperature_through_hot_peak':True,'arms':dataset},indent=2,sort_keys=True))
