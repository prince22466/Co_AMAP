"""Read-only diagnostic matching against evaluator's actual native-water trace."""
from pathlib import Path
import json,hashlib,os
W=Path(__file__).parent
native=Path(os.environ.get('V70_NATIVE_PHYSICAL_TRACE','/tmp/v70-denver5-diagnosis/physical68/rows.jsonl'))
def rows(p):
 with p.open() as f:
  for s in f:
   if s.endswith('\n'):yield json.loads(s)
legacy=list(rows(native));current=list(rows(W/'denver-4370/trace.jsonl'))
assert len(current)==4370 and len(legacy)>=4370
refs=[];active=[];gaps=[];service_commands=[];spells=[];mismatches=[]
for old,new in zip(legacy[:4370],current):
 assert old['step']==new['step'] and old['end']==new['stamp']
 w=old['water']['0'];tank=w['sensed_tank_K'];ref=new['reference_tank_K'];actual=new['sensed_tank_K']
 if ref is not None:refs.append(abs(tank-ref))
 if w['peak_effective_valve']>0:
  active.append(abs(tank-actual));service_commands.append(old['step'])
 if abs(tank-actual)>1e-4:
  gaps.append(old['step'])
  if not spells or spells[-1][1]!=old['step']-1:spells.append([old['step'],old['step']])
  else:spells[-1][1]=old['step']
  if w['peak_effective_valve']>0:mismatches.append(old['step'])
snapshots={}
for i,room in [(1011,'room_70'),(4320,'room_58')]:
 a,b=legacy[i],current[i];x=a['actual_room'][room];y=b['target_rooms'][room]
 snapshots[str(i)]={'room':room,'native_temperature_K':x['K'],'rejoin_temperature_K':y['K'],'native_n':x['n'],'rejoin_n':y['n'],'native_tank_before_K':a['tank_before_K'],'rejoin_tank_before_K':b['sensed_tank_K']}
 assert x['K']==y['K'] and x['n']==y['n']
res={'native_physical_trace_sha256':hashlib.sha256(native.read_bytes()).hexdigest(),'checked_prefix_steps':len(current),'matching_reference_observations':len(refs),'max_abs_reference_error_K':max(refs),'original_positive_valve_commands':len(active),'max_abs_actual_tank_error_when_native_valves_positive_K':max(active),'actual_tank_disagreement_over_1e-4K_steps':len(gaps),'actual_tank_disagreement_spells':spells,'disagreement_when_native_valves_positive':mismatches,'original_regression_targets':snapshots,'scope':'Historically exposed Denver5 stock prefix only; no policy reads this trace.'}
assert max(refs)<=1e-4 and max(active)<=1e-4 and not mismatches
(W/'physical-verification.json').write_text(json.dumps(res,indent=2)+'\n');print(json.dumps(res,indent=2))
