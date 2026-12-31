"""Evaluator-side comparison; raw observation or occupancy vectors are never output."""
import json,sys,hashlib
from pathlib import Path
import numpy as np
from collections import Counter,defaultdict
base=Path(sys.argv[1]);p=Path(sys.argv[2]);out=Path(sys.argv[3]);out.mkdir(exist_ok=True,parents=True)
def load(f):
 with f.open()as s:return [json.loads(l)for l in s if l.rstrip().endswith('}')]
ref=load(base)
N=len(ref[0]['action']['discrete_action'])-1
keys=('total','energy','carbon','comfort')
def metrics(rows):
 C=np.asarray([r['action']['continuous_action'] for r in rows]);D=np.asarray([r['action']['discrete_action'] for r in rows])
 active=D[:,:N]>0;P=1000*(1+C[:,1:3*N:3]);R=(1+C[:,2:3*N:3])/2;SAT=295+10*C[:,:3*N:3]
 h=hashlib.sha256()
 for c,d in zip(C,D):h.update(c.astype(np.float32).tobytes());h.update(d.astype(np.int32).tobytes())
 return {**{k:float(np.mean([r[k]for r in rows]))for k in keys},
         **{k:float(np.sum([r[k]for r in rows]))for k in ('fan_kWh','chiller_kWh','gas_kWh')},
         'peak_excursion_K':max(r['peak_excursion']for r in rows),'ahu_on_intervals':int(active.sum()),
         'run_transitions':int(np.count_nonzero(active[1:]!=active[:-1])),
         'water_run_commands':int(D[:,-1].sum()),
         'water_hot_setpoint_commands':int(np.sum(C[:,3*N]>=.999999)),
         'min_pressure_200Pa_intervals':int(np.sum(active&(P<=200.001))),
         'max_recirc_70pct_intervals':int(np.sum(active&(R>=.699999))),
         'min_sat_285K_intervals':int(np.sum(active&(SAT<=285.001))),
         'mean_controller_ms':float(np.mean([r['controller_ms']for r in rows])),
         'action_sha256':h.hexdigest()}
results={}
for d in sorted(p.glob('SG7*')):
 if not (d/'trace.jsonl').is_file() or not (d/'summary.json').is_file():continue
 s=json.loads((d/'summary.json').read_text());a=load(d/'trace.jsonl');n=min(len(a),len(ref))
 if d.name=='SG7_broad_continuous_4109' and s['status']=='running':s['status']='stopped_on_dry_service_bug'
 if not n:continue
 a=a[:n];b=ref[:n]
 assert all(x['timestamp']==y['timestamp'] and x['room_occ']==y['room_occ']for x,y in zip(a,b))
 A=metrics(a);B=metrics(b)
 daily=defaultdict(list);phase=defaultdict(list)
 for i,(x,y) in enumerate(zip(a,b)):
  daily[x['timestamp'][:10]].append(i)
  hour=int(x['timestamp'][11:13]);ph='opening'if 3<=hour<8 else 'core'if 8<=hour<16 else 'closing'if 16<=hour<19 else 'other'
  phase[ph].append(i)
 def group(sets):
  return {k:{'steps':len(ix),'baseline':float(np.mean([b[i]['total'] for i in ix])),
          'direct':float(np.mean([a[i]['total'] for i in ix])),
          'sum_loss_delta':float(sum(a[i]['total']-b[i]['total']for i in ix))}
          for k,ix in sets.items()}
 changed=sum(x['action']!=y['action']for x,y in zip(a,b))
 results[d.name]={'matched_steps':n,'start':b[0]['timestamp'],'end':b[-1]['timestamp'],'status':s['status'],
                  'notebook_sha':s['notebook_sha'],'scenario_config_sha':s['config_sha'],'seed':s['seed'],
                  'metrics':A,'baseline_metrics':B,'pct_loss_change':100*(A['total']/B['total']-1),
                  'changed_commands':changed,'runtime_seconds':s['runtime_seconds'],
                  'counters':s['attempt1_counters'],'daily':group(daily),'phase':group(phase)}
 print(d.name,n,s['status'],'loss',round(A['total'],9),'delta%',round(results[d.name]['pct_loss_change'],3),'changed',changed,'on delta',A['ahu_on_intervals']-B['ahu_on_intervals'])
(out/'comparison.json').write_text(json.dumps(results,indent=2)+'\n')
