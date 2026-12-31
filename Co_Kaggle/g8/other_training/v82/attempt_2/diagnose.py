"""Evaluator-side first-divergence cumulative recovery cost diagnostics."""
import json,sys
from pathlib import Path
import numpy as np
p=Path(sys.argv[1]);out=Path(sys.argv[2]);ref_path=Path(sys.argv[3])
def read(f):
    with f.open() as s:return [json.loads(l)for l in s if l.rstrip().endswith('}')]
ref=read(ref_path);m=np.array([60*int(x['timestamp'][11:13])+int(x['timestamp'][14:16]) for x in ref])
keys=('total','energy','carbon','comfort','fan_kWh','chiller_kWh','gas_kWh')
def arr(rows):return np.array([[x[k] for k in keys]for x in rows])
b=arr(ref);resource=b[:,1]+b[:,2]
result={'baseline':{'steps':len(ref),'comfort_loss_share':float(b[:,3].sum()/b[:,0].sum()),'resource_loss_shares':{k:float(resource[ix].sum()/resource.sum())for k,ix in {'opening_0500_0630':(m>=300)&(m<=390),'closing_1800_1900':(m>=1080)&(m<=1140),'core_0635_1755':(m>390)&(m<1080),'other':(m<300)|(m>1140)}.items()}},'first_divergence':{}}
for d in sorted(p.glob('SG7*')):
 if not (d/'trace.jsonl').is_file() or not (d/'summary.json').is_file():continue
 s=json.loads((d/'summary.json').read_text());a=read(d/'trace.jsonl');n=min(s['steps'],len(a),len(ref));a=a[:n];y=ref[:n]
 assert all(r['timestamp']==z['timestamp'] and r['room_occ']==z['room_occ']for r,z in zip(a,y))
 i=next((i for i,(r,z)in enumerate(zip(a,y))if r['action']!=z['action']),None)
 if i is None:result['first_divergence'][d.name]={'matched_steps':n,'first_step':None};continue
 delta=arr(a)-b[:n];r={'matched_steps':n,'first_step':i,'timestamp':a[i]['timestamp'],'windows':{}}
 for h in (1,3,6,12,24,72,288):
  if i+h>n:continue
  D=delta[i:i+h].sum(0)
  r['windows'][str(h)]={'minutes':h*5,'delta_cumulative_loss':float(D[0]),'delta_cumulative_comfort':float(D[3]),'delta_electricity_kWh':float(D[4]+D[5]),'delta_gas_kWh':float(D[6])}
 result['first_divergence'][d.name]=r
out.write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
