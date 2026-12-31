"""Evaluator-side only, no raw/hidden observations in aggregate results."""
import json,sys,hashlib
from pathlib import Path
import numpy as np
from collections import defaultdict
p=Path(sys.argv[1]);out=Path(sys.argv[2]);out.mkdir(exist_ok=True,parents=True)
base_path=Path(sys.argv[3])
def load(f):
 with f.open() as s:return [json.loads(l)for l in s if l.rstrip().endswith('}')]
ref=load(base_path);N=len(ref[0]['action']['discrete_action'])-1
keys=('total','energy','carbon','comfort')
def metrics(rows):
 C=np.asarray([r['action']['continuous_action'] for r in rows]);D=np.asarray([r['action']['discrete_action'] for r in rows]);active=D[:,:N]>0
 h=hashlib.sha256()
 for c,d in zip(C,D):h.update(c.astype(np.float32).tobytes());h.update(d.astype(np.int32).tobytes())
 return {**{k:float(np.mean([r[k]for r in rows]))for k in keys},
         **{k:float(np.sum([r[k]for r in rows]))for k in ('fan_kWh','chiller_kWh','gas_kWh')},
         'peak_excursion_K':max(r['peak_excursion']for r in rows),'ahu_on_intervals':int(active.sum()),
         'run_transitions':int(np.count_nonzero(active[1:]!=active[:-1])),
         'water_run_commands':int(D[:,-1].sum()),'water_hot_setpoint_commands':int(np.sum(C[:,3*N]>=.999999)),
         'mean_controller_ms':float(np.mean([r['controller_ms']for r in rows])),'action_sha256':h.hexdigest()}
def group(a,b,sets):
 result={}
 for k,ix in sets.items():
  ma=metrics([a[i]for i in ix]);mb=metrics([b[i]for i in ix])
  result[str(k)]={'steps':len(ix),'baseline_loss':mb['total'],'variant_loss':ma['total'],'sum_delta_loss':len(ix)*(ma['total']-mb['total']),
                 'pct_delta_loss':100*(ma['total']/mb['total']-1)if mb['total'] else None,
                 'variant':{q:ma[q] for q in (*keys,'peak_excursion_K','fan_kWh','chiller_kWh','gas_kWh','ahu_on_intervals')},
                 'baseline':{q:mb[q] for q in (*keys,'peak_excursion_K','fan_kWh','chiller_kWh','gas_kWh','ahu_on_intervals')}}
 return result
res={}
for d in sorted(p.glob('SG7*')):
 if not (d/'trace.jsonl').is_file() or not (d/'summary.json').is_file():continue
 s=json.loads((d/'summary.json').read_text());a=load(d/'trace.jsonl');n=min(len(a),len(ref))
 if not n:continue
 a=a[:n];b=ref[:n]
 assert all(x['timestamp']==y['timestamp'] and x['room_occ']==y['room_occ']for x,y in zip(a,b))
 A=metrics(a);B=metrics(b);changed=sum(x['action']!=y['action']for x,y in zip(a,b))
 daily=defaultdict(list);phase=defaultdict(list);dayopening=defaultdict(list);dayclosing=defaultdict(list)
 for i,(x,y) in enumerate(zip(a,b)):
  ts=x['timestamp'];day=ts[:10];minute=int(ts[11:13])*60+int(ts[14:16]);daily[day].append(i)
  if 5*60<=minute<=6*60+30:ph='opening';dayopening[day].append(i)
  elif 18*60<=minute<=19*60:ph='closing';dayclosing[day].append(i)
  elif 6*60+30<minute<18*60:ph='occupied_core'
  else:ph='other'
  phase[ph].append(i)
 res[d.name]={'matched_steps':n,'start':b[0]['timestamp'],'end':b[-1]['timestamp'],'status':s['status'],
              'notebook_sha':s['notebook_sha'],'scenario_config_sha':s['config_sha'],'seed':s['seed'],
              'metrics':A,'baseline_metrics':B,'pct_loss_change':100*(A['total']/B['total']-1),
              'changed_commands':changed,'runtime_seconds':s['runtime_seconds'],'counters':s['attempt2_counters'],
              'daily':group(a,b,daily),'phases':group(a,b,phase),
              'daily_opening':group(a,b,dayopening),'daily_closing':group(a,b,dayclosing)}
 print(d.name,n,s['status'],'loss',round(A['total'],9),'delta%',round(res[d.name]['pct_loss_change'],3),'changed',changed)
# Keep the published comparison compact. Detailed per-window records are
# reproducible from locally generated official simulator traces, not shipped.
flat={}
for k,v in res.items():
    r={a:b for a,b in v.items() if a not in ('daily','phases','daily_opening','daily_closing')}
    for sec in ('daily','phases','daily_opening','daily_closing'):
        r[sec]={x:{'steps':y['steps'],'baseline_loss':y['baseline_loss'],'variant_loss':y['variant_loss'],
                   'pct_delta_loss':y['pct_delta_loss'],'sum_delta_loss':y['sum_delta_loss'],
                   'delta_energy':y['variant']['energy']-y['baseline']['energy'],
                   'delta_carbon':y['variant']['carbon']-y['baseline']['carbon'],
                   'delta_comfort':y['variant']['comfort']-y['baseline']['comfort'],
                   'delta_electricity_kWh':(y['variant']['fan_kWh']+y['variant']['chiller_kWh'])-(y['baseline']['fan_kWh']+y['baseline']['chiller_kWh']),
                   'delta_gas_kWh':y['variant']['gas_kWh']-y['baseline']['gas_kWh'],
                   'peak_excursion_K':y['variant']['peak_excursion_K']}for x,y in v[sec].items()}
    flat[k]=r
daily_out=out/'daily';daily_out.mkdir(exist_ok=True)
for k,v in flat.items():
    daily={section:v.pop(section) for section in ('daily','daily_opening','daily_closing')}
    (daily_out/f'{k}.json').write_text(json.dumps(daily,separators=(',',':'),allow_nan=False)+'\n')
(out/'comparison.json').write_text(json.dumps(flat,separators=(',',':'),allow_nan=False)+'\n')
