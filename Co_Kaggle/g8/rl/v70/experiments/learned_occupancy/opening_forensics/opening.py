"""Read-only forensic analysis of already-exposed paired Denver traces.

No simulator, model inference, training, scoring changes or fresh case.
Inputs are existing JSONL logs and original gateway action mapping.
"""
import argparse,json,math,hashlib
from pathlib import Path
import numpy as np
p=argparse.ArgumentParser()
for k in ('v68','v70','guard','learned','rejoin','mapping','out'):p.add_argument('--'+k,type=Path,required=True)
a=p.parse_args()
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
labels=('v68','v70','guard','learned')
def rows(p):
    return [json.loads(s) for s in p.open() if s.endswith('\n')]
data={k:rows(getattr(a,k)) for k in labels}
assert {len(q) for q in data.values()}=={1160}
ref=data['v68'];learn=data['learned']
assert all([q['occ_hash'] for q in data[k]]==[q['occ_hash'] for q in ref] and
           [q['end'] for q in data[k]]==[q['end'] for q in ref] for k in labels)
rr=rows(a.rejoin)
assert len(rr)==8640
assert all(rr[i]['stamp']==ref[i]['end'] for i in range(len(ref)))
# Locate the final occupied block; verify the reported nine ticks, not select them from outcomes.
begin=len(ref)-1
while begin>0 and ref[begin-1]['occupied']>0:begin-=1
assert begin==1151 and len(ref)-begin==9
m=json.loads(a.mapping.read_bytes());C=m['cfields'];D=m['dfields'];upper=297.
# The exposed stock case's recorded ordinary occupied temperature band.
assert all(z['hi']==upper for i in range(begin,len(ref)) for z in ref[i]['actual_room'].values() if z['n']>0)
cross=[]
for i in range(begin,len(ref)):
    r,s=ref[i],learn[i]
    if r['hot']==s['hot']:continue
    u,v=r['all_room_temps'],s['all_room_temps']
    ups=[k for k in u if u[k]<=upper<v[k]];downs=[k for k in u if v[k]<=upper<u[k]]
    # Unique all-room exceedance plus actual occupied count logically identifies occupied room;
    # full zone occupancy values are NOT stored; do not claim exact number of occupants.
    assert len(ups)==1 and not downs and s['hot']==1 and r['hot']==0
    hotrooms=[k for k,z in v.items() if z>upper]
    assert hotrooms==ups and not any(z>upper for z in u.values())
    room=ups[0];ahu=next(k for k,R in m['ahu_rooms'].items() if room in R)
    ulp=float(np.spacing(np.float32(upper)));delta=v[room]-upper
    assert rr[i]['native_action_match'] and rr[i]['rooms'][1]==0. and rr[i]['rooms'][3]==0.
    cross.append({'tick':i,'end':r['end'],'room':room,'ahu':ahu,
                  'occupied_status_inferred':'Unique physically exceeding room at a tick with exactly one actual occupied hot room; mathematically entails positive occupancy. Exact occupant count for this room absent.',
                  'upper_comfort_K':upper,'temperatures_K':{k:data[k][i]['all_room_temps'][room] for k in labels},
                  'learned_excess_K':delta,'learned_minus_native_K':v[room]-u[room],
                  'float32_ulp_at_upper_K':ulp,'excess_float32_ulps':delta/ulp,
                  'rejoin':{'actual_hot_room_count':rr[i]['rooms'][1],'actual_worst_hot_K':rr[i]['rooms'][3],
                            'exact_native_action':rr[i]['native_action_match'],
                            'measured_room_temperature':'not separately captured; occupied room cannot exceed upper bound because actual count is zero'}})
assert len(cross)==1
room=cross[0]['room'];ahu=cross[0]['ahu'];num=room.split('_')[1]
def controls(k,i):
    q=data[k][i];prev=data[k][i-1]
    c=dict(zip(C,q['cmd_continuous']));d=dict(zip(D,q['cmd_discrete']))
    label='ahs_'+ahu
    run=d[label+'_supervisor_run_command']
    P=max(200.,1000.*(1+c[label+'_supply_air_static_pressure_setpoint'])) if run else 0.
    S=295+10*c[label+'_supply_air_temperature_setpoint'];rc=min(.7,max(0.,.5*(1+c[label+'_recirculation_percentage_command'])))
    ds={r:max(.1,.5*(1+c['VAV_'+r.split('_')[1]+'_supply_air_damper_percentage_command'])) for r in m['ahu_rooms'][ahu]} if run else {}
    w=d['hws_supervisor_run_command'];water_scale=math.sqrt(max(0.,min(1.,.5*(1+c['hws_differential_pressure_setpoint']))))
    effective={r:w*water_scale*.5*(1+c['VAV_'+r.split('_')[1]+'_reheat_valve_percentage_command']) for r in m['ahu_rooms'][ahu]}
    # Public stock formula and design coefficients; this is a command-based prediction,
    # NOT measured physical flow/coil delivery for room47 (not logged).
    flows={r:damp*2.*math.sqrt(P/2000.) for r,damp in ds.items()}
    fsum=sum(flows.values());cap_scale=min(1.,20./fsum) if fsum>0 else 0.
    out=q['water']['0']['min_outdoor_K']
    rt=[prev['all_room_temps'][r] for r in m['ahu_rooms'][ahu]]
    mix_bounds=[rc*min(rt)+(1-rc)*out,rc*max(rt)+(1-rc)*out]
    return dict(ahu_run=run,command_sat_K=S,command_pressure_Pa=P,command_recirc=rc,
                room_damper_fraction=ds.get(room,0.),room_effective_valve_fraction=effective[room],
                commanded_uncapped_room_air_m3s=flows.get(room,0.),commanded_AHU_total_air_m3s=fsum,
                commanded_room_air_after_stock_cap_m3s=flows.get(room,0.)*cap_scale,
                ahu_effective_valve_sum=sum(effective.values()),ahus_other_effective_valves={r:v for r,v in effective.items() if r!=room},
                outside_K=out,estimated_prior_mixed_air_bound_K=mix_bounds,
                prior_room_K=prev['all_room_temps'][room],actual_end_room_K=q['all_room_temps'][room],
                before_tank_K=q['tank_before_K'],actual_total_building_water_m3s=q['actual_total_water_flow_m3_s'],
                native_vacancy_proposals=q.get('vacancy_actual_evaluation',{}).get('native_proposals'),
                learned_guard_calls=q['guard_calls'],all_AHU_decision_counts=q.get('new_decisions',{}))
events=[i for i in range(1,len(learn)) if learn[i]['guard_calls']>learn[i-1]['guard_calls']]
firstdiff={f'{a}_vs_{b}':next(i for i,(x,y) in enumerate(zip(data[a],data[b])) if x['action_digest']!=y['action_digest']) for a,b in [('v68','v70'),('v70','learned'),('v70','guard')]}
hist_ticks=(1149,1150,1151,1152,1153,1154,1155,1156,1157,1158,1159)
rejoin_verified=[{'tick':i,'exact_native_action':rr[i]['native_action_match'],'actual_hot':rr[i]['rooms'][1],'actual_cold':rr[i]['rooms'][0],
                   'before_actual_tank_K':rr[i]['sensed_tank_K'],'virtual_reference_tank_K':rr[i]['reference_tank_K'],'active_gap_count':rr[i]['actual_service_gap_steps']} for i in hist_ticks]
opening={k:{'occupied_roomsteps':sum(r['occupied'] for r in data[k][begin:]),'hot_steps':sum(r['hot'] for r in data[k][begin:]),
            'cold_steps':sum(r['cold'] for r in data[k][begin:]),'worst_hot_K':max(r['extreme_K'][1] for r in data[k][begin:]),
            'worst_cold_K':max(r['extreme_K'][0] for r in data[k][begin:]),
            'weighted_E_C_D':{q:sum(r['parts'][q] for r in data[k][begin:])/9 for q in ('energy','carbon','comfort')}} for k in labels}
result=dict(scope='Already-exposed frozen Denver5 diagnostic only; no new model, outcome-guided tuning or simulator run.',
            log_sha256={k:sha(getattr(a,k)) for k in (*labels,'rejoin','mapping')},steps=1160,
            matched_occupancy_hashes=True,opening_indices=[1151,1159],opening_references=opening,
            added_hot_events=cross,first_changed_action_indices=firstdiff,
            learned_first_last_veto=[events[0],events[-1]],learned_veto_call_count=len(events),
            decision_and_thermal_history={str(i):{k:controls(k,i) for k in labels} for i in hist_ticks},
            corrected_rejoin_existing_history=rejoin_verified,
            limitations=['Room47 actual airflow, delivered reheat, return-air area-weighted temperature, occupancy count and per-AHU choice labels were not instrumented separately. Command-derived flow and mixed bounds are predictions from public stock formula/prior temperatures, not physical meter evidence.',
                         'V70 vs V68 differs after t658 storage retention; learned vs V70 differs earlier t385 vacancy veto. All are independent trajectories, not a same-state intervention. Common crossing across V70/guard/learned and corrected rejoin-native parity indicate hypothesis, not unique causal attribution. All learned vetoes occurred before the opening.'])
a.out.write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
print(json.dumps({'cross':cross,'opening':opening,'firstdiff':firstdiff,'veto_first_last':result['learned_first_last_veto'],'last_history':result['decision_and_thermal_history']['1159']},indent=2))
