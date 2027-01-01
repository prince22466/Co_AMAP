"""Evaluator-side upper bound on room-floor opportunities on factual trace.
No altered trajectory or physical recovery is assumed. The actual savings
cannot be inferred from this upper bound."""
import json,datetime,math
from pathlib import Path
import numpy as np
from hazard_history import HazardHistory
R=Path(__file__).parent
rows=[json.loads(l)for l in (R.parent/'attempt_5/SG7_base_stock/trace.jsonl').open()]
contract=json.loads((R/'public_contract.json').read_text());units=contract['ahus'];N=np.array([r['public_obs'][-1]for r in rows]);P=np.array([r['estimated_occupied_probability']for r in rows]);Y=np.array([r['actor_order_occupancy']for r in rows]);ts=[datetime.datetime.fromisoformat(r['timestamp'])-datetime.timedelta(minutes=5)for r in rows]
H=HazardHistory(P.shape[1],min_days=3);raw_energy=0.;q_energy=0.;room_extra=0.;floor_energy=0.;by={}
for i,(r,t) in enumerate(zip(rows,ts)):
 H.observe(t.hour*12+t.minute//5,t.weekday()<5,P[i],N[i]);f=H.predict((3,6,12,24))
 if not (t.weekday()<5 and 6<=t.hour<19):continue
 raw_energy+=r['fan_kWh']+r['chiller_kWh'];day=t.date().isoformat();v=by.setdefault(day,dict(total_kWh=0.,headroom_kWh=0.,eligible=0,above_floor=0,floor_available_kWh=0.))
 v['total_kWh']+=r['fan_kWh']+r['chiller_kWh']
 if f is None:continue
 p,s=f;eligible=(P[i]<.1)&(p[-1]<.1)&(s[-1]>=3)
 v['eligible']+=int(eligible.sum())
 # At fixed shared action, coil+fan energy proportional to group flow.
 ca=np.array(r['action']['continuous_action']);da=np.array(r['action']['discrete_action']);j=0;flows=[];qual=[];floor=[]
 for u in units:
  Z=u['zone'];d=(1+ca[[z['damper']for z in Z]])*.5;pk=math.sqrt(max(0.,5*(1+ca[u['unit']['pressure']])));on=da[u['unit']['run']];x=d*pk*on
  m=eligible[j:j+len(Z)];j+=len(Z)
  v['above_floor']+=int(np.sum(m&(d>.10001)&(on>0)))
  flows.extend(x);qual.extend(np.maximum(0.,x-.1*pk*on)*m);floor.extend(np.minimum(x,.1*pk*on)*m)
 denom=max(1.e-9,sum(flows));z=(r['fan_kWh']+r['chiller_kWh'])*sum(qual)/denom;w=(r['fan_kWh']+r['chiller_kWh'])*sum(floor)/denom
 v['headroom_kWh']+=z;v['floor_available_kWh']+=w
 q_energy+=z;floor_energy+=w
out=dict(total_occupied_hours_kWh=raw_energy,above_floor_immediate_headroom_proxy_kWh=q_energy,eligible_floor_energy_proxy_kWh=floor_energy,days=by,note='Fixed command energy allocation proxy, not physical savings. All recovery and supply-reset tradeoffs excluded.')
(R/'hazard_headroom.json').write_text(json.dumps(out,indent=2));print(json.dumps(out,indent=2))
