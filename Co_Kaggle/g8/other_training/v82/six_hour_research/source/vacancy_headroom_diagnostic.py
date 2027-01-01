"""Offline-only potential analysis on the matched factual controller trace.
Never loaded by submission or research policy. Only aggregate outputs.
"""
import json,numpy as np
from pathlib import Path
R=Path(__file__).parent;C=json.load(open(R/'public_contract.json'));rs=[json.loads(l)for l in (R/'../attempt_5/SG7_base_stock/trace.jsonl').open()]
N=len(rs);n=sum(len(u['zone'])for u in C['ahus']);p=np.array([r['estimated_occupied_probability']for r in rs]);y=np.array([r['actor_order_occupancy']for r in rs]);assert p.shape==y.shape==(N,n)
flow=np.zeros((N,n));headroom=flow.copy();i=0
for u in C['ahus']:
  m=len(u['zone']);D=np.array([[(1+r['action']['continuous_action'][z['damper']])*.5 for z in u['zone']]for r in rs])
  P=np.sqrt(np.clip(5*(1+np.array([r['action']['continuous_action'][u['unit']['pressure']]for r in rs])),0,None))
  on=np.array([r['action']['discrete_action'][u['unit']['run']]for r in rs],bool)
  flow[:,i:i+m]=D*P[:,None]*on[:,None];headroom[:,i:i+m]=np.maximum(D-.1,0)*P[:,None]*on[:,None];i+=m
# A rough pro-rata chiller/fan energy proxy, not a simulator saving.
meter=np.array([r['chiller_kWh']+r['fan_kWh']for r in rs]);alloc=headroom/np.maximum(flow.sum(1,keepdims=True),1.e-10)*meter[:,None]
hour=np.array([int(r['timestamp'][11:13])+int(r['timestamp'][14:16])/60 for r in rs]);head=y.sum(1)
rows=[]
for phase,mask in [('opening',(hour>=4)&(hour<8)),('core',(hour>=8)&(hour<15)),('closing',(hour>=15)&(hour<19))]:
 mask=mask&(head>0)
 for horizon in (1,6,12):
  empty=np.zeros_like(y,dtype=bool)
  for t in range(N-horizon+1):empty[t]=np.all(y[t:t+horizon]<=0,axis=0)
  for threshold in (.025,.05,.1,.2,.4,.6):
   for streak in (1,3,6):
    conf=np.zeros_like(empty)
    for t in range(streak-1,N):conf[t]=np.all(p[t-streak+1:t+1]<threshold,axis=0)
    eligible=conf&mask[:,None]&(headroom>1.e-6);e=alloc[eligible].sum();valid=eligible&empty
    rows.append(dict(phase=phase,horizon=horizon,threshold=threshold,streak=streak,eligible=int(eligible.sum()),vacancy_precision=float(valid.sum()/max(1,eligible.sum())),energy_proxy_kWh=float(e),vacant_energy_proxy_kWh=float(alloc[valid].sum()),risk_energy_proxy_kWh=float(alloc[eligible&~empty].sum()),oracle_vacant_energy_proxy_kWh=float(alloc[empty&mask[:,None]].sum()),phase_meter_kWh=float(meter[mask].sum())))
out=dict(note='Evaluator-only diagnostic; pro-rata above-floor energy proxy not realized savings. True room occupancy never runtime input.',rows=rows)
(R/'vacancy_headroom_diagnostic.json').write_text(json.dumps(out,indent=2))
for r in rows:
 if r['horizon']==6 and r['streak']==3 and r['threshold']in(.025,.1,.4,.6):print(r)
