"""Aggregate benchmark/branch traces offline; never used by inference."""
from pathlib import Path
import json,sys,numpy as np,collections,hashlib
p=Path(sys.argv[1]).resolve();out=Path(sys.argv[2]).resolve();out.mkdir(exist_ok=True)
def load(d):
 with (d/'trace.jsonl').open() as f:return [json.loads(l)for l in f if l.rstrip().endswith('}')]
ref=load(p/'SG7_base_4109')
N=len(ref[0]['action']['discrete_action'])-1
base={};results={}
def digest(rows):
 h=hashlib.sha256()
 for r in rows:
  h.update(np.asarray(r['action']['continuous_action'],np.float32).tobytes());h.update(np.asarray(r['action']['discrete_action'],np.int32).tobytes())
 return h.hexdigest()
def metrics(rows):
 C=np.asarray([r['action']['continuous_action'] for r in rows]);D=np.asarray([r['action']['discrete_action'] for r in rows])
 # Singapore 7 gateway groups [SAT,pressure,recirc] for each AHU;
 # building hot water and room actuators follow. This is evaluator-only.
 active=D[:,:N]>0;P=1000*(1+C[:,1:3*N:3]);R=(1+C[:,2:3*N:3])/2;SAT=295+10*C[:,:3*N:3]
 return {**{k:float(np.mean([r[k]for r in rows]))for k in ('total','energy','carbon','comfort','controller_ms')},
         **{k:float(np.sum([r[k]for r in rows]))for k in ('fan_kWh','chiller_kWh','gas_kWh')},
         'peak_excursion_K':max(r['peak_excursion']for r in rows),'ahu_on_intervals':int(active.sum()),
         'min_pressure_200Pa_intervals':int(np.sum(active&(P<=200.001))),
         'max_recirc_70pct_intervals':int(np.sum(active&(R>=.699999))),
         'min_sat_285K_intervals':int(np.sum(active&(SAT<=285.001))),
         'water_run_commands':int(D[:,-1].sum()),'action_sha256':digest(rows)}
for d in sorted(p.glob('SG7*')):
 if not (d/'trace.jsonl').is_file():continue
 a=load(d);n=min(len(a),len(ref))
 if not n:continue
 assert all(x['timestamp']==y['timestamp'] and x['room_occ']==y['room_occ']for x,y in zip(a[:n],ref[:n]))
 b=metrics(ref[:n]);v=metrics(a[:n]);s=json.loads((d/'summary.json').read_text())
 delta=100*(v['total']/b['total']-1)if b['total'] else 0
 results[d.name]={'matched_steps':n,'start':ref[0]['timestamp'],'end':ref[n-1]['timestamp'],'status':s['status'],
                  'notebook_sha':s['notebook_sha'],'scenario_config_sha':s['config_sha'],'seed':s['seed'],
                  'metrics':v,'baseline_metrics':b,'pct_loss_change':delta,
                  'changed_commands':sum(x['action']!=y['action']for x,y in zip(a[:n],ref[:n])),
                  'runtime_seconds':s['runtime_seconds'],'counters':s['attempt1_counters']}
out.joinpath('comparison.json').write_text(json.dumps(results,indent=2)+'\n')
branches={}
for kind in ('branch_probe','direct_off_probe','direct_off_wide_probe'):
 d=p/kind
 if not d.exists():continue
 rs=[json.loads(f.read_text())for f in sorted(d.glob('*_*.json'))]
 rec=json.loads((d/'receipt.json').read_text())if(d/'receipt.json').is_file()else{}
 # Do not publish individual public observation rows, hidden room labels,
 # or complete command vectors. Selected step indices and outcome aggregates
 # suffice to reproduce the counterfactual diagnostic.
 selection=json.loads((d/'selection.json').read_text())
 out.joinpath(kind+'_selection.json').write_text(json.dumps(selection)+'\n')
 arm={}
 for label in sorted(set(x['kind']for x in rs)):
  x=[v for v in rs if v['kind']==label];e=[v for v in x if not v['same']]
  counters=collections.Counter()
  for v in x:counters.update({k:q for k,q in v['counters'].items() if not k.startswith('max_')})
  stats={'attempted':len(x),'changed':len(e),'counters':dict(counters)}
  for key in ('max_current_hot_K','max_free_hot_K'):
   vv=[v['counters'][key] for v in e if key in v['counters']]
   if vv:stats[key+'_distribution']={'min':min(vv),'median':float(np.median(vv)),'max':max(vv)}
  stats['horizons']={}
  for h in ('1','6','12','24'):
   y=[v['horizons'][h]for v in e if h in v['horizons']]
   stats['horizons'][h]={'n':len(y),'wins':sum(v['total']<0 for v in y),'sum_deltas':{k:sum(v[k]for v in y)for k in ('total','energy','carbon','comfort','fan_kWh','chiller_kWh')},
                             'max_peak_extra_K':max([v['peak_extra_K']for v in y],default=0.)}
  arm[label]=stats
 branches[kind]={'receipt':rec,'arms':arm}
out.joinpath('branch_aggregates.json').write_text(json.dumps(branches,indent=2)+'\n')
print(json.dumps({k:(v['matched_steps'],v['status'],v['metrics']['total'],v['changed_commands'])for k,v in results.items()},indent=2))
