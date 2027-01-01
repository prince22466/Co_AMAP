"""Aggregate comparison of the four matched closed-loop arms.
No room IDs, raw occupancy labels, or exact command vectors exported.
"""
import json,numpy as np
from pathlib import Path
R=Path(__file__).parent
src={'promoted':'../attempt_5/SG7_base_stock/trace.jsonl','raw_heat':'runs/raw_stack_retry/raw_base/trace.jsonl','raw_heat_pulse':'runs/raw_stack_retry/raw_pulse/trace.jsonl','pulse_only':'runs/full_initial/screen_v_pulse_blend_close_0.98/trace.jsonl'}
d={k:[json.loads(x)for x in (R/v).open()]for k,v in src.items()};assert all(len(x)==4109 for x in d.values())
C=json.load(open(R/'public_contract.json'));z=[z for u in C['ahus']for z in u['zone']]
k=max(range(4109),key=lambda i:d['raw_heat_pulse'][i]['peak_excursion']);m=np.array(d['promoted'][k]['actor_order_occupancy'])>0
result={}
for key,rows in d.items():
 assert all(r['timestamp']==b['timestamp'] and r['room_occ']==b['room_occ']for r,b in zip(rows,d['promoted']))
 q=rows[k];A=np.array(q['action']['continuous_action']);dam=(A[[v['damper']for v in z]]+1)/2
 result[key]=dict(mean_loss=float(np.mean([r['total']for r in rows])),mean_comfort=float(np.mean([r['comfort']for r in rows])),peak_K=max(r['peak_excursion']for r in rows),matched_worst_interval_peak_K=q['peak_excursion'],matched_interval_comfort=q['comfort'],mean_damper_of_rooms_occupied_at_matched_interval=float(dam[m].mean()),mean_damper_other_rooms=float(dam[~m].mean()),mean_AHU_SAT_K=float(np.mean([295+A[u['unit']['supply']]*10 for u in C['ahus']])))
out=dict(matched_step=k,matched_timestamp=d['promoted'][k]['timestamp'],arms=result,observation='Raw-heat plus pulse has a late occupied excursion, coinciding with reduced airflow to occupied rooms. This is a trajectory comparison, not a controlled causal isolation of single command.',note='Evaluator-only diagnostic; no hidden label used by policy and no raw room IDs or commands exported.')
(R/'pulse_interaction_diagnostic.json').write_text(json.dumps(out,indent=2));print(json.dumps(out,indent=2))
