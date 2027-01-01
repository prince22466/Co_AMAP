"""Evaluator-side only, aggregate receipts. No raw observations, occupancy,
commands or individual loss rows are exported."""
import json
from pathlib import Path
import numpy as np
R=Path(__file__).parent.resolve()
def rows(path):
 if not path.exists():return []
 result=[]
 with path.open()as f:
  for l in f:
   try:result.append(json.loads(l))
   except json.JSONDecodeError:break
 return result
def compare(base,cand):
 b,c=Path(base),Path(cand)
 a=rows(b/'trace.jsonl');z=rows(c/'trace.jsonl')
 n=min(len(a),len(z));a=a[:n];z=z[:n]
 if not n:return {'status':'waiting','common_steps':0}
 matched=all(x['timestamp']==y['timestamp'] and x['room_occ']==y['room_occ']for x,y in zip(a,z))
 if not matched:return {'status':'exogenous_mismatch','common_steps':n}
 diff=[i for i,(x,y) in enumerate(zip(a,z))if x['action']!=y['action']]
 keys=('total','energy','carbon','comfort')
 lossdiff=[i for i,(x,y) in enumerate(zip(a,z))if any(x[k]!=y[k]for k in keys)]
 means=lambda q:{k:float(np.mean([x[k]for x in q]))for k in keys}
 lat=lambda q:float(np.mean([x['controller_ms']for x in q]))
 summary=lambda p: json.load((p/'summary.json').open()) if (p/'summary.json').exists()else{}
 bs,cs=summary(b),summary(c)
 return {'status':'complete' if bs.get('status')==cs.get('status')=='complete' and bs.get('steps')==cs.get('steps')==n else 'prefix',
 'common_steps':n,'exact_commands':n-len(diff),'exact_losses':n-len(lossdiff),'first_command_diff':diff[0]if diff else None,'first_loss_diff':lossdiff[0]if lossdiff else None,
 'base_mean_losses':means(a),'candidate_mean_losses':means(z),'base_mean_controller_ms':lat(a),'candidate_mean_controller_ms':lat(z),'controller_speedup':lat(a)/max(1.e-9,lat(z)),
 'base_p95_ms':float(np.quantile([x['controller_ms']for x in a],.95)),'candidate_p95_ms':float(np.quantile([x['controller_ms']for x in z],.95)),
 'base_peak_K':max(x['peak_excursion']for x in a),'candidate_peak_K':max(x['peak_excursion']for x in z),
 'base_summary':{k:bs.get(k)for k in ['status','steps','runtime_seconds','inclusive_runtime_seconds','peak_rss_MiB','notebook_sha']},
 'candidate_summary':{k:cs.get(k)for k in ['status','steps','runtime_seconds','inclusive_runtime_seconds','peak_rss_MiB','notebook_sha']}}
if __name__=='__main__':
 pairs={'sg7_combined':(R.parent/'long_research/runs/final_compact_probe/compact_disagreement_0.91_0.5',R/'full_combined_sg7'),
        'sg7_final':(R.parent/'long_research/runs/final_compact_probe/compact_disagreement_0.91_0.5',R/'full_final_sg7'),
        'sg4_30day':(R/'full_base_sg4',R/'full_network_sg4'),'fairbanks2_prefix':(R/'cold_base',R/'cold_final')}
 d={k:compare(*v)for k,v in pairs.items()}
 print(json.dumps(d,indent=2));(R/'comparisons.json').write_text(json.dumps(d,indent=2))
