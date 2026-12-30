"""Generate offline oracle target trajectories with gradual readiness and
preconditioning, and iterative error correction from a completed trajectory."""
import json,itertools,sys
from pathlib import Path
import numpy as np
from datetime import datetime,timedelta
r=Path(__file__).parent.resolve();root=r.parent
b=[json.loads(l)for l in open(root/'delayed/results/baseline.jsonl')][:940];N=864;R=30
O=np.array([v['room_occ']for v in b])>0
T=np.array([v['room_temp']for v in b]);clock=[datetime.fromisoformat(x['timestamp'])-timedelta(minutes=5)for x in b]
slot=np.array([t.hour*12+t.minute//5 for t in clock]);day=np.array([t.weekday()for t in clock])
J=len(O);wait=np.full((J,R),999,int)
for t in range(J-1,-1,-1):wait[t]=np.where(O[t],0,np.minimum(999,wait[t+1]+1)if t+1<J else 999)
p=[]
def plan(lead,depth,margin=.08,midday=0.,terminal=False,vac=303.,nightonly=False):
 arr=np.full((N,R),vac);arr[O[:N]]=297.-margin
 for j in range(R):
  starts=np.flatnonzero(O[:,j]&np.r_[True,~O[:-1,j]])
  for t in starts:
   if t>=N+lead:continue
   if nightonly and not (72<=slot[t]<108):continue
   st=max(0,t-lead)
   temp=max(297.,T[max(st-1,0),j]);end=297.-margin-depth
   for k in range(st,min(t,N)):
    if O[k,j]:continue
    u=(k-st+1)/(t-st);tar=temp+(end-temp)*u
    arr[k,j]=min(arr[k,j],tar)
 if midday:
  # Gradual pre-cooling before 12:00 price step, only where occupied.
  for t in range(N):
   if day[t]<5 and 132<=slot[t]<144:
    f=(slot[t]-132+1)/12
    arr[t]=np.where(O[t],arr[t]-midday*f,arr[t])
 if terminal:
  arr[-1]=np.minimum(arr[-1],np.maximum(297.,T[N-1]+.02))
 return arr
for lead,depth in itertools.product([3,6,9,12,18,24],[0.,.5,1.0]):
 ar=plan(lead,depth)
 p.append(dict(id=f'warmup_ramp_l{lead}_d{depth}',mode='trajectory',plan_mode='oracle',target=ar.tolist(),use_fit=True,margin=.08))
for lead,depth in [(6,.5),(12,.5),(18,.5),(12,1.),(24,1.0)]:
 for mid in [.3,.7]:
  ar=plan(lead,depth,midday=mid)
  p.append(dict(id=f'warmup_midday_l{lead}_d{depth}_mid{mid}',mode='trajectory',plan_mode='oracle',target=ar.tolist(),use_fit=True,margin=.08))
for lead in [3,6,12]:
 ar=plan(lead,0.,terminal=True)
 p.append(dict(id=f'warmup_terminal_l{lead}',mode='trajectory',plan_mode='oracle',target=ar.tolist(),use_fit=True,margin=.08))
# Fine iterative learning from best previously measured oracle trajectory,
# maintaining the actual comfort band rather than optimizing on a proxy.
best=r/'phase2/oracle_fit_l1_m0.08_v2'
x=[json.loads(l)for l in open(best/'trace.jsonl')]
actual=np.array([v['room_temp']for v in x])
old=np.where(wait[:N]<=1,296.92,299.)
for eta,edge in itertools.product([.3,.6,1.0],[296.96,296.985,297.0]):
 ar=old.copy();ar[O[:N]]=np.clip(old[O[:N]]+eta*(edge-actual[O[:N]]),296.5,297.15)
 # Keep empty rooms not needed imminently above the comfort band.
 p.append(dict(id=f'ilc_oracle_eta{eta}_edge{edge}',mode='trajectory',plan_mode='oracle',target=ar.tolist(),use_fit=True,margin=.06))
(r/'warmup_params.json').write_text(json.dumps(p));print(len(p))
