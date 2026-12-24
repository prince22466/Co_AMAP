"""Reconcile exact historical and actual rejoin diagnostic runs; no tuning."""
from pathlib import Path
import math,json,os
W=Path(__file__).parent
PRE=Path(os.environ['V70_STRICT_GUARD'])
OLD=Path(os.environ['V70_OLD_ATLANTA'])
def lines(p):
 with p.open() as f:
  for s in f:
   if s.endswith('\n'): yield json.loads(s)

def atlanta():
 a=json.loads((OLD/'receipt.json').read_text())
 b=json.loads((W/'atlanta-1152/receipt.json').read_text())
 s=json.loads((PRE/'atlanta-1152/receipt.json').read_text())
 assert len({a['occ'],b['occ'],s['occ']})==1 and a['steps']==s['steps']==b['steps']==1152
 assert (a['loss_mean'],a['action_sha'],a['meters'])==(s['loss'],s['actions'],s['meters'])
 assert a['start_inventory']==s['initial_inventory'] and a['end_inventory']==s['end_inventory']
 x=list(lines(PRE/'atlanta-1152/trace.jsonl')); y=list(lines(W/'atlanta-1152/trace.jsonl'));assert len(x)==len(y)==1152
 ref=[abs(z['reference_tank_K']-v['sensed_tank_K']) for v,z in zip(x,y) if z['reference_tank_K'] is not None]
 hr=[abs(y[h['t']-1]['reference_tank_K']-h['tank_K']) for h in a['hours']]
 m=sum((v['rooms']==z['rooms'] and v['weighted_parts'][0]==z['weighted_parts'][0]) for v,z in zip(x,y))
 event=y[575]
 res=dict(case=b['case'],scope='Previously exposed 96-hour development case, not generalization or acceptance',steps=b['steps'],native_loss=a['loss_mean'],rejoin_loss=b['loss'],
  relative_delta_pct=100*(b['loss']/a['loss_mean']-1),weighted_D_E_C_relative_pct=[100*(v/(a['parts_sum'][k]/1152)-1) for k,v in zip(('comfort','energy','carbon'),b['weighted_parts'])],
  native_meters=a['meters'],rejoin_meters=b['meters'],native_action_matches=b['original_action_matches'],actual_service_gap_steps=b['actual_service_gap_steps'],unverified_gap_steps=b['unverified_gap_steps'],
  inverse_compensation_steps=b['inverse_compensation_steps'],floor_steps=b['hold_steps'],wait_steps=b['rejoin_wait_steps'],floor_K=b['retained_floor_K'],actual_and_reference_before_first_service=[event['sensed_tank_K'],event['reference_tank_K']],
  native_reference_checks=len(ref),max_reference_error_K=max(ref),hourly_reference_checks=len(hr),max_hourly_reference_error_K=max(hr),exact_per_step_comfort_and_tail_matches=m,
  exact_all_by_room_and_opening_stats=(s['by_room']==b['by_room'] and s['by_room_opening']==b['by_room_opening']),
  native_raw_energy_saved_kWh=a['meters']['gas_boiler']-b['meters']['gas_boiler'],
  nominal_retained_sensible_kWh=(b['retained_floor_K']-310)*a['start_inventory']['tank_kwh_per_k'],
  start_inventory_exact=a['start_inventory']==b['initial_inventory'],terminal_inventory_exact=a['end_inventory']==b['end_inventory'],
  strict_guard_exact_reference=(a['loss_mean']==s['loss'] and s['original_action_matches']==1152 and s['hold_steps']==0),snapshot='Atlanta was also tested with strict full precharge guard: exact no-op, 157 denied.')
 assert b['actual_service_gap_steps']==b['unverified_gap_steps']==b['inverse_compensation_steps']==0
 assert m==1152 and max(ref)<=1e-4 and max(hr)<=1e-4 and res['exact_all_by_room_and_opening_stats']
 (W/'atlanta-comparison.json').write_text(json.dumps(res,indent=2)+'\n');print(json.dumps(res,indent=2))

def denver():
 p=W/'denver-4370/receipt.json'
 if not p.exists() or not (PRE/'denver-4370/receipt.json').exists():return
 b=json.loads(p.read_text());a=json.loads((PRE/'denver-4370/receipt.json').read_text()); assert a['occ']==b['occ'] and a['steps']==b['steps']==4370
 assert a['original_action_matches']==a['baseline_reward_matches']==4370 and a['hold_steps']==0
 x=list(lines(PRE/'denver-4370/trace.jsonl'));y=list(lines(W/'denver-4370/trace.jsonl'));assert len(x)==len(y)==4370
 ref=[abs(v['sensed_tank_K']-z['reference_tank_K']) for v,z in zip(x,y) if z['reference_tank_K'] is not None]
 m=sum((v['rooms']==z['rooms'] and v['weighted_parts'][0]==z['weighted_parts'][0]) for v,z in zip(x,y))
 targets={str(i):{k:[x[i]['target_rooms'].get(k),y[i]['target_rooms'].get(k)] for k in ('room_58','room_70')} for i in [1011,4320]}
 res=dict(case=b['case'],scope='Exposed diagnostic prefix, covering both original regression peaks',steps=b['steps'],native_loss=a['loss'],rejoin_loss=b['loss'],
  relative_delta_pct=100*(b['loss']/a['loss']-1),weighted_D_E_C_relative_pct=[100*(v/u-1) if u else None for u,v in zip(a['weighted_parts'],b['weighted_parts'])],
  native_meters=a['meters'],rejoin_meters=b['meters'],exact_per_step_comfort_and_tail_matches=m,exact_all_by_room_and_opening_stats=(a['by_room']==b['by_room'] and a['by_room_opening']==b['by_room_opening']),
  actual_service_gap_steps=b['actual_service_gap_steps'],unverified_gap_steps=b['unverified_gap_steps'],inverse_compensation_steps=b['inverse_compensation_steps'],floor_K=b['retained_floor_K'],floor_steps=b['hold_steps'],wait_steps=b['rejoin_wait_steps'],
  max_reference_error_K=max(ref),native_reference_checks=len(ref),native_action_matches=b['original_action_matches'],target_room_pair_at_original_peak_steps=targets,
  tail_before=a['tail'],tail_after=b['tail'],terminal_inventory_equal=a['end_inventory']==b['end_inventory'])
 (W/'denver-comparison.json').write_text(json.dumps(res,indent=2)+'\n');print(json.dumps(res,indent=2))

if __name__=='__main__':atlanta();denver()
