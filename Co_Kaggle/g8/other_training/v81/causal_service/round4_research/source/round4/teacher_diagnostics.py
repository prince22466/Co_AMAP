import json,csv
from pathlib import Path
import numpy as np
r=Path(__file__).parent.parent.resolve();root=r.parent.parent
meta=json.load(open(root/'delayed/meta.json'));rooms=sorted(meta['zone_action_indices']);dam=np.array([meta['zone_action_indices'][k]['supply_air_damper_percentage_command'] for k in rooms]);rh=np.array([meta['zone_action_indices'][k]['reheat_valve_percentage_command'] for k in rooms]);print('meta fields',list(meta)[:30],'rooms',len(rooms),'SAT indices',meta['temp_indices'],'pres',meta['pressure_indices'],'recirc',meta['recirculation_indices'])
paths={'V81':root/'delayed/results/baseline.jsonl','guard':r/'round3/flow_conf_4109/trace.jsonl','teacher':root/'trajectory_search/round2_final_trials/round2_final_m0.0_term0.004/trace.jsonl'}
D={}
for name,p in paths.items():
 q=[json.loads(l)for l in p.open()][:864];print(name,q[0].keys());D[name]=q
assert all([z['timestamp']for z in q]==[z['timestamp']for z in D['V81']]for q in D.values())
M=np.array([int(z['timestamp'][11:13])*60+int(z['timestamp'][14:16])for z in D['V81']]);phase=np.select([(M>=300)&(M<390),(M>=390)&(M<960),(M>=960)&(M<=1140)],['open','core','close'],default='night')
for n,q in D.items():
 c=np.array([z['action']['continuous_action'] for z in q]);d=np.array([z['action']['discrete_action']for z in q]);print(n,c.shape,d.shape)
 sat=295+10*c[:,:9:3];p=1000*(c[:,1:9:3]+1)/2;rc=(1+c[:,2:9:3])/2;dm=(1+c[:,dam])/2
 keys=['total','energy','carbon','comfort','fan_kWh','chiller_kWh'];x=np.array([[z[k]for k in keys]for z in q])
 # masked AHU on frames, use room temperature and evaluator occupancy only for retrospective analysis.
 for ph in ['open','core','close','night']:
  m=(phase==ph);on=d[m,:3].astype(bool);satx=sat[m][on];px=p[m][on];rcx=rc[m][on];rr=dict(run=n,phase=ph,steps=int(m.sum()),**dict(zip(keys,x[m].sum(0).tolist())),SAT_K=float(satx.mean())if len(satx)else None,SAT_min_share=float(np.mean(satx<285.01))if len(satx)else None,pressure_min_share=float(np.mean(px<200.01))if len(px)else None,recirc_max_share=float(np.mean(rcx>.699))if len(rcx)else None,damper_pct=float(dm[m].mean()*100),AHU_on=int(on.sum()))
  print(json.dumps(rr))
