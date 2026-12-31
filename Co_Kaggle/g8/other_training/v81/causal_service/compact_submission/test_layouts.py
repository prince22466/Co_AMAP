"""Synthetic cross-layout gateway smoke test, using official static metadata.
No physical steps or evaluator data; copies only public observation shape and
clock, maps uniform/similar room/AHU readings for a synthetic larger layout.
Not a performance or generalization benchmark.
"""
import json,sys,time,re,hashlib
from pathlib import Path
from types import SimpleNamespace
import numpy as np
r=Path(__file__).resolve().parent.parent;p=r/'v81_compact';root=r.parent.parent
sys.path.insert(0,str(root/'repo'))
from Co_Kaggle.g8.rl.common.simulator import load_controller,validate_action
nb=p/'submission-nb - Version 81.ipynb';T=load_controller(81,path=nb);g=T.get_action.__globals__
reference=json.loads((root/'delayed/meta.json').read_text());fields=reference['observation_field_names'];mapping={x:i for i,x in enumerate(fields)}
with (r/'round4/lp_open_risk_4109/trace.jsonl').open() as f:
 public=[np.asarray(json.loads(line)['public_obs'],np.float32)for j,line in enumerate(f) if 300<=j<312]
report=[]
for name,meta_path in [('atlanta_85','broad_value/batch2/atlanta/meta.json'),('denver_36','broad_value/batch2/denver/meta.json'),('phoenix_39','broad_value/batch3/phoenix/meta.json')]:
 meta=json.loads((root/meta_path).read_text());spec={k:SimpleNamespace(shape=(meta['n_'+k],))for k in ('continuous_action','discrete_action')};pol=T(meta,spec);loc=meta['observation_field_names'];idx=[];missing=[]
 for f in loc:
  candidate=f
  if candidate not in mapping:
   candidate=re.sub(r'^VAV_(\d+)_',lambda m:'VAV_'+str((int(m[1])-1)%30+1)+'_',candidate);candidate=re.sub(r'ahu_(\d+)_',lambda m:'ahu_'+str((int(m[1])-1)%3+1)+'_',candidate)
  idx.append(mapping.get(candidate,-1));missing.append(candidate not in mapping)
 valid=np.array(idx)>=0;lat=[];obs=None
 for row in public:
  obs=np.zeros(len(loc),np.float32);obs[valid]=row[np.array(idx)[valid]]
  # Keep measured weather cold for Denver; normalized units are identical across metadata.
  if name.startswith('denver'):
   for j,f in enumerate(loc):
    if f.endswith('outside_air_temperature_sensor'):
     nm=meta['observation_normalization_metadata']['outside_air_temperature_sensor'];obs[j]=(278-nm['sample_mean'])/nm['sample_std']
  t=time.monotonic();validate_action(pol.get_action(obs.copy()),spec);lat.append((time.monotonic()-t)*1e3)
 report.append({'layout':name,'rooms':sum(len(u['zones'])for u in pol.baseline.ahus),'ahus':len(pol.baseline.ahus),'callbacks':len(public),'continuous_commands':meta['n_continuous_action'],'binary_commands':meta['n_discrete_action'],'mapped_fields':int(valid.sum()),'total_fields':len(loc),'median_ms':float(np.median(lat)),'max_ms':float(max(lat))})
 print(report[-1],flush=True)
(p/'layout_smoke.json').write_text(json.dumps({'scope':'synthetic observations mapped to official metadata; no physical simulation or loss','layouts':report,'notebook_sha256':hashlib.sha256(nb.read_bytes()).hexdigest()},indent=2)+'\n')
