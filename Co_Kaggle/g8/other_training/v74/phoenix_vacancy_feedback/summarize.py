"""Summarize private diagnostic replays into a compact review receipt.
No room/occupancy/action arrays are emitted. Event summaries are causal
diagnostic evidence on one known FIT case, not independent validation.
"""
from pathlib import Path
import json
import numpy as np
P=Path(__file__).parent
def read(name):return json.loads((P/name).read_text())
x,y=[read('full_admission/'+v+'.private.json') for v in ('v72','v73')]
def d(x,t):return next(z for z in x['steps'] if z['t']==t)
def result(x,t):
    v=d(x,t)
    a=v['action']['continuous_action']
    return dict(zone7_occupied_temperature_K=v['rooms'][6][1],zone7_vacancy_permission=bool(v['vacant'][6]),
      zone7_damper_fraction=(1+a[17])/2.,zone7_reheat_valve_fraction=(1+a[18])/2.)
def diag(x,t):
    v=d(x,t);o=v.get('admission',{});p,q=v['count_current'],v['count_future60'];u=v.get('intent');m=np.array(v['rooms'])
    a=v['action']['continuous_action']
    disp=next(c for c in v['calls'] if c['fn']=='dispatch')
    idle=np.array(disp['low'])-np.array(disp['gain'])*np.array(disp['lower'])
    now_risk=disp['current'][6]<294. or disp['current'][6]>297.
    C=dict(zone7_current_K=disp['current'][6],zone7_idle_K=idle[6],zone7_air_surrogate_kW_per_K=disp['out'][0][6],zone7_absolute_reheat_valve_surrogate=disp['out'][2][6],
        zone7_admission_score=o['admission_score'][6],admission_threshold=o['threshold'],zone7_old_p_vacant_now=o['vacancy_now'][6],zone7_old_p_vacant_action=o['vacancy_action'][6],
        zone7_old_admit_vacant=(bool(o['admit_vacant'][6]) if o['admit_vacant'] is not None else None),zone7_new_count_current_Pocc=p['occ'][6],zone7_new_count_current_expected_count=p['expected'][6],zone7_new_count_future60_Pocc=q['occ'][6],zone7_new_count_future60_expected_count=q['expected'][6],
        zone7_v73_urgency=u['urgency'][6] if u else None,zone7_current_outside_comfort=now_risk,
        shared_ahu_decision_changes={k:w-disp['before'].get(k,0) for k,w in disp['after'].items() if w-disp['before'].get(k,0)},
        zone7_measured_reward_temp_K=m[6,1],zone7_evaluator_occupied=bool(m[6,0]>0),zone7_vacancy_permission=bool(v['vacant'][6]))
    if 'same_state_disabled' in v:
        z=v['same_state_disabled']['action'];C['max_abs_normalized_continuous_action_change_from_optional_planner']=float(max(abs(np.array(z['continuous_action'])-np.array(a))))
        C['optional_planner_changed_discrete']=z['discrete_action']!=v['action']['discrete_action']
    return C
probes={}
for f in ['v73-disable2323-1.private.json','v73-disable2324-1.private.json','v73-disable2323-2.private.json','v73-veto2328.private.json']:
    a=read(f)
    c=np.array([max(0.,294.-d(a,t)['rooms'][6][1]) for t in range(2328,2333)])
    probes[f.split('.private')[0]]=dict(matched_prefix_steps=a['matched'],worst_zone7_cold_deviation_K_over_five_ticks=float(max(c)),zone7_cold_Kmin_over_five_ticks=float(5*c.sum()),
       false_vacancy_ticks_over_five=int(sum(d(a,t)['vacant'][6] and d(a,t)['rooms'][6][0]>0 for t in range(2328,2333))),first_material_step_temp_K=d(a,2328)['rooms'][6][1])
out=dict(case='Phoenix04/tr-count04',source_notebooks={v['arm']:v['pin'] for v in (x,y)},exact_prefix_hash_matches={v['arm']:v['matched'] for v in (x,y)},material_example_ticks_2328_2329={str(t):{v['arm']:diag(v,t) for v in (x,y)} for t in (2328,2329)},diagnostic_probe_results=probes,
         caveat='Historical known FIT diagnosis. Intervention decision tick is evaluator-selected; veto experiment is not a deployable policy or threshold calibration. No official/Kaggle performance claim.')
print(json.dumps(out,indent=2))
