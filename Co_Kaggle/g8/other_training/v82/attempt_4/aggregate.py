"""Private simulator traces -> aggregate matched comparison, no raw readings."""
import json,sys,hashlib
from pathlib import Path
from collections import defaultdict, Counter
import numpy as np
p=Path(sys.argv[1]);out=Path(sys.argv[2]);out.mkdir(exist_ok=True,parents=True)
def read(f):return [json.loads(l)for l in f.open() if l.rstrip().endswith('}')]
ref=read(p/'SG7_base_4109/trace.jsonl')
legacy=read(p.parent/'attempt_3/SG7_base_4109/trace.jsonl') if (p.parent/'attempt_3/SG7_base_4109/trace.jsonl').is_file() else []
assert not legacy or all(x['action']==y['action'] and x['total']==y['total'] for x,y in zip(ref,legacy)), 'instrumented base diverged'
keys=('total','energy','carbon','comfort')
def metrics(rows):
 if not rows:return None
 h=hashlib.sha256()
 for r in rows:
  h.update(np.asarray(r['action']['continuous_action'],np.float32).tobytes());h.update(np.asarray(r['action']['discrete_action'],np.int32).tobytes())
 return {**{k:float(np.mean([r[k]for r in rows]))for k in keys},
  **{k:float(np.sum([r[k]for r in rows]))for k in ('fan_kWh','chiller_kWh','gas_kWh')},
  'peak_excursion_K':max(float(r['peak_excursion'])for r in rows),
  'ahu_on_intervals':sum(sum(r['action']['discrete_action'][:-1])for r in rows),
  'action_sha256':h.hexdigest(),'mean_controller_ms':float(np.mean([r['controller_ms']for r in rows]))}
def compare(a,b,ix):
 A=metrics([a[i]for i in ix]);B=metrics([b[i]for i in ix])
 if not A:return {'steps':0}
 return {'steps':len(ix),'mean_loss':A['total'],'baseline_mean_loss':B['total'],'pct_delta_loss':100.*(A['total']/B['total']-1)if B['total'] else None,
  'delta_electricity_kWh':(A['fan_kWh']+A['chiller_kWh'])-(B['fan_kWh']+B['chiller_kWh']),
  'delta_gas_kWh':A['gas_kWh']-B['gas_kWh'],'delta_comfort_loss_sum':(A['comfort']-B['comfort'])*len(ix),
  'peak_excursion_K':A['peak_excursion_K'],'baseline_peak_excursion_K':B['peak_excursion_K'],
  'changed_commands':sum(a[i]['action']!=b[i]['action']for i in ix)}
res={};daily_dir=out/'daily';daily_dir.mkdir(exist_ok=True)
for path in sorted(p.glob('SG7_*')):
 if not (path/'summary.json').is_file() or not (path/'trace.jsonl').is_file():continue
 s=json.loads((path/'summary.json').read_text());a=read(path/'trace.jsonl');n=min(len(a),len(ref),s['steps']);a=a[:n];b=ref[:n]
 if not n:continue
 assert all(x['timestamp']==y['timestamp'] and x['room_occ']==y['room_occ']for x,y in zip(a,b))
 A=metrics(a);B=metrics(b);changed=[i for i,(x,y)in enumerate(zip(a,b))if x['action']!=y['action']]
 groups=defaultdict(list);daily=defaultdict(list)
 zero=[i for i,x in enumerate(b)if x.get('public_schedule_now') and x.get('public_headcount')==0.]
 eval_positive=[i for i in zero if sum(b[i]['room_occ'])>0]
 eval_empty=[i for i in zero if sum(b[i]['room_occ'])==0]
 recover=set()
 for i in zero:
  if i+1<n and b[i+1].get('public_headcount',0)>0:
   recover.update(range(i+1,min(n,i+13)))
 positive=[i for i,x in enumerate(b)if x.get('public_schedule_now') and x.get('public_headcount',0)>0]
 for i,x in enumerate(a):
  ts=x['timestamp'];day=ts[:10];minute=int(ts[11:13])*60+int(ts[14:16]);daily[day].append(i)
  ph='opening' if 300<=minute<=390 else ('closing' if 1080<=minute<=1140 else ('core' if 390<minute<1080 else 'other'))
  groups[ph].append(i)
 all_daily={k:compare(a,b,ix)for k,ix in daily.items()}
 (daily_dir/(path.name+'.json')).write_text(json.dumps(all_daily,separators=(',',':'),allow_nan=False))
 res[path.name]={'status':s['status'],'matched_steps':n,'start':a[0]['timestamp'],'end':a[-1]['timestamp'],'notebook_sha':s['notebook_sha'],'seed':s['seed'],'config_sha':s['config_sha'],
  'metrics':A,'baseline_metrics':B,'pct_loss_change':100*(A['total']/B['total']-1),'changed_commands':len(changed),'first_changed_step':changed[0]if changed else None,
  'counters':s.get('attempt4_counters',{}),'phases':{k:compare(a,b,ix)for k,ix in groups.items()},
  'scheduled_zero_headcount':compare(a,b,zero),'scheduled_zero_actual_empty_eval_only':compare(a,b,eval_empty),
  'scheduled_zero_actual_occupied_eval_only':compare(a,b,eval_positive),'first_hour_after_zero_to_positive':compare(a,b,sorted(recover)),
  'scheduled_positive':compare(a,b,positive),'scheduled_zero_native_ahu_on':sum(sum(b[i]['action']['discrete_action'][:-1])for i in zero),
  'scheduled_zero_native_holiday':sum(bool(b[i].get('native_holiday_mode'))for i in zero),
  'fast_reasons':dict(Counter(a[i].get('a4_fast_reason','disabled')for i in zero))}
 print(path.name,n,s['status'],f"{A['total']:.9f}",f"{res[path.name]['pct_loss_change']:+.3f}%",len(changed),flush=True)
(out/'comparison.json').write_text(json.dumps(res,indent=2,allow_nan=False))
