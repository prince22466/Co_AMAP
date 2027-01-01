import json,datetime
from pathlib import Path
import numpy as np
from hazard_history import HazardHistory
R=Path(__file__).parent
rows=[json.loads(l)for l in (R.parent/'attempt_5/SG7_base_stock/trace.jsonl').open()]
N=np.array([r['public_obs'][-1]for r in rows]);P=np.array([r['estimated_occupied_probability']for r in rows]);Y=np.array([r['actor_order_occupancy']for r in rows]);ts=[datetime.datetime.fromisoformat(r['timestamp'])-datetime.timedelta(minutes=5)for r in rows]
hs=[3,6,12,24];HH=HazardHistory(P.shape[1],min_days=3);p=np.ones((len(rows),len(hs),P.shape[1]));n=np.zeros_like(p)
for i,t in enumerate(ts):
 HH.observe(t.hour*12+t.minute//5,t.weekday()<5,P[i],N[i])
 q=HH.predict(hs)
 if q is not None:p[i],n[i]=q
# Determine false-vacancy hazard for candidate release windows on factual
# trace, held out by chronology. Labels never input to HazardHistory.
results=[]
for split in ('week1','week2'):
 ids=np.arange(len(rows));mask=(ids<2016)if split=='week1'else(ids>=2016)
 active=np.array([t.weekday()<5 and 6<=t.hour<19 for t in ts]);mask&=active
 for j,h in enumerate(hs):
  future=np.stack([np.max(Y[i:min(len(Y),i+h+1)],axis=0)>0 for i in range(len(Y))])
  for cut in (.05,.1,.2,.3):
   cur=(P<.1)&mask[:,None]
   chosen=cur&(p[:,j]<cut)&(n[:,j]>=3)
   results.append(dict(split=split,horizon=h,threshold=cut,current_low=int(cur.sum()),current_future_risk=float(future[cur].mean()),qualified=int(chosen.sum()),qualified_future_risk=float(future[chosen].mean())if chosen.any()else None))
(R/'hazard_screen_3days.json').write_text(json.dumps(results,indent=2))
for r in results:
 if r['threshold'] in (.1,.2):print(r)
