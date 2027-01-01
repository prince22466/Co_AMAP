"""Evaluator-only aggregate loss, forecast and covariance checks.
Raw sensor/occupancy/command rows remain private.
"""
import json,sys,hashlib
from pathlib import Path
from collections import defaultdict
import numpy as np
from sklearn.metrics import average_precision_score,brier_score_loss,mean_absolute_error
p=Path(sys.argv[1]);out=Path(sys.argv[2]);out.mkdir(exist_ok=True,parents=True)
base_path=p/'SG7_base_4109/trace.jsonl'
def read(f):
 with f.open() as s:return [json.loads(l)for l in s if l.rstrip().endswith('}')]
ref=read(base_path);keys=('total','energy','carbon','comfort')
pred_path=p/'SG7_collect_baseline_4109/trace.jsonl'
pred_ref=read(pred_path) if pred_path.is_file() else []
def metrics(rows):
 C=np.asarray([r['action']['continuous_action'] for r in rows]);D=np.asarray([r['action']['discrete_action']for r in rows]);active=D[:,:-1]>0
 h=hashlib.sha256()
 for c,d in zip(C,D):h.update(c.astype(np.float32).tobytes());h.update(d.astype(np.int32).tobytes())
 return {**{k:float(np.mean([r[k]for r in rows]))for k in keys},
  **{k:float(np.sum([r[k]for r in rows]))for k in ('fan_kWh','chiller_kWh','gas_kWh')},
  'peak_excursion_K':max(float(r['peak_excursion'])for r in rows),'ahu_on_intervals':int(active.sum()),
  'water_run_commands':int(D[:,-1].sum()),'action_sha256':h.hexdigest(),'mean_controller_ms':float(np.mean([r['controller_ms']for r in rows]))}
def predictive(rows):
 rows=[x for x in rows if 'estimated_count'in x]
 if not rows:return None
 y=np.asarray([x['actor_order_occupancy']for x in rows]);mu=np.asarray([x['estimated_count']for x in rows]);p=np.clip(np.asarray([x['estimated_occupied_probability']for x in rows]),0.,1.);occ=y>0
 if not occ.any():return None
 return {'frames':len(rows),'count_MAE':float(mean_absolute_error(y.ravel(),mu.ravel())),
 'occupied_count_MAE':float(mean_absolute_error(y[occ],mu[occ])),'occupancy_Brier':float(brier_score_loss(occ.ravel(),p.ravel())),
 'vacancy_AP':float(average_precision_score((~occ).ravel(),(1-p).ravel()))if (~occ).any() else None,
 'vacancy_precision_at_p_le_0_1':float(np.mean(~occ[p<=.1]))if (p<=.1).any() else None,'vacancy_predictions_at_p_le_0_1':int((p<=.1).sum())}
def group(a,b):
 A=metrics(a);B=metrics(b)
 result={'steps':len(a),'baseline_loss':B['total'],'variant_loss':A['total'],'pct_delta_loss':100*(A['total']/B['total']-1)if B['total'] else None,
 'delta_electricity_kWh':(A['fan_kWh']+A['chiller_kWh'])-(B['fan_kWh']+B['chiller_kWh']),'delta_gas_kWh':A['gas_kWh']-B['gas_kWh'],
 'delta_energy':A['energy']-B['energy'],'delta_carbon':A['carbon']-B['carbon'],'delta_comfort':A['comfort']-B['comfort'],
 'peak_excursion_K':A['peak_excursion_K'],'prediction':predictive(a)}
 for tag in ('a3','a3_residual'):
  x=[r[tag]for r in a if tag in r]
  if x:
   result[tag]={'mean_trusted_room_share':float(np.mean([t['trusted']/max(1,t['rooms'])for t in x])),'mean_sigma_K':float(np.mean([t['mean_sigma_K']for t in x])),
    'mean_param_sigma_K':float(np.mean([t['param_sigma_K']for t in x])),'mean_coverage':float(np.mean([t['mean_coverage']for t in x])),'updates_at_end':x[-1]['updates']}
 return result
def paired_prediction(a):
 pred_a=[];pred_b=[]
 for x,y in zip(a,pred_ref):
  if 'estimated_count' not in x or 'estimated_count' not in y:continue
  assert x['timestamp']==y['timestamp'] and x['actor_order_occupancy']==y['actor_order_occupancy']
  pred_a.append(x);pred_b.append(y)
 if not pred_a:return None
 return {'matched_frames':len(pred_a),'variant':predictive(pred_a),'baseline':predictive(pred_b)}
res={};daily_dir=out/'daily';daily_dir.mkdir(exist_ok=True)
action_map=json.loads((p/'action_map.json').read_text())
def change_types(a,b):
 ac=np.asarray([r['action']['continuous_action']for r in a]);bc=np.asarray([r['action']['continuous_action']for r in b])
 ad=np.asarray([r['action']['discrete_action']for r in a]);bd=np.asarray([r['action']['discrete_action']for r in b])
 room=np.any(ac[:,action_map['room_continuous']]!=bc[:,action_map['room_continuous']],1)
 ahu=np.any(ac[:,action_map['ahu_continuous']]!=bc[:,action_map['ahu_continuous']],1)|np.any(ad[:,action_map['ahu_discrete']]!=bd[:,action_map['ahu_discrete']],1)
 water=np.any(ac[:,action_map['water_continuous']]!=bc[:,action_map['water_continuous']],1)|np.any(ad[:,action_map['water_discrete']]!=bd[:,action_map['water_discrete']],1)
 return {'room_only':int(np.sum(room&~ahu&~water)),'ahu_only':int(np.sum(ahu&~room&~water)),'room_and_ahu':int(np.sum(room&ahu&~water)),'includes_water_change':int(np.sum(water)),'unchanged':int(np.sum(~room&~ahu&~water))}
def first_recovery(a,b,idx):
 if idx is None:return None
 w={}
 for h in (1,3,6,12,24,72,288):
  if idx+h>len(a):continue
  x=a[idx:idx+h];y=b[idx:idx+h];d=lambda k:float(sum(r[k]for r in x)-sum(r[k]for r in y))
  w[str(h)]={'minutes':h*5,'delta_cumulative_loss':d('total'),'delta_electricity_kWh':d('fan_kWh')+d('chiller_kWh'),'delta_gas_kWh':d('gas_kWh'),'delta_comfort_loss':d('comfort')}
 return w
for path in sorted(p.glob('SG7_*')):
 if not (path/'trace.jsonl').is_file() or not (path/'summary.json').is_file():continue
 s=json.loads((path/'summary.json').read_text());a=read(path/'trace.jsonl');n=min(len(a),len(ref),s['steps'])
 if not n:continue
 a=a[:n];b=ref[:n]
 assert all(x['timestamp']==y['timestamp'] and x['room_occ']==y['room_occ']for x,y in zip(a,b)),path
 A=metrics(a);B=metrics(b);changed=[i for i,(x,y)in enumerate(zip(a,b))if x['action']!=y['action']]
 daily=defaultdict(list);phase=defaultdict(list)
 for i,x in enumerate(a):
  ts=x['timestamp'];day=ts[:10];minute=int(ts[11:13])*60+int(ts[14:16]);daily[day].append(i)
  ph='opening' if 300<=minute<=390 else ('closing' if 1080<=minute<=1140 else ('core' if 390<minute<1080 else 'other'))
  phase[ph].append(i)
 def gg(sub):return {k:group([a[i]for i in ix],[b[i]for i in ix])for k,ix in sub.items()}
 res[path.name]={'matched_steps':n,'status':s['status'],'start':a[0]['timestamp'],'end':a[-1]['timestamp'],'notebook_sha':s['notebook_sha'],'config_sha':s['config_sha'],'weights_sha':s.get('a3_weights_sha'),'seed':s['seed'],
  'metrics':A,'baseline_metrics':B,'pct_loss_change':100*(A['total']/B['total']-1),'changed_commands':len(changed),'first_changed_step':changed[0]if changed else None,'action_change_types':change_types(a,b),'first_change_recovery':first_recovery(a,b,changed[0]if changed else None),
  'runtime_seconds':s['runtime_seconds'],'a3_core_model_frames':s.get('a3_core_model_frames',0),'counters':s.get('attempt3_counters',{}),'service_counters':{k:v for k,v in s.get('counters',{}).items()if k.startswith(('v83_release_','v83_coast_','r3_confirmed_vacancy','r4_open_'))},'estimator':s.get('a3_estimator'),'residual_estimator':s.get('a3_residual_estimator'),'prediction':predictive(a),'paired_prediction':paired_prediction(a),'phases':gg(phase)}
 (daily_dir/(path.name+'.json')).write_text(json.dumps(gg(daily),separators=(',',':'),allow_nan=False))
 print(path.name,n,s['status'],f"{A['total']:.9f}",f"{res[path.name]['pct_loss_change']:+.3f}%",'changed',len(changed),flush=True)
(out/'comparison.json').write_text(json.dumps(res,indent=2,allow_nan=False))
