"""Diagnostic-only attribution. The saved room sensor maps to reward temperature at +2 calls.
Assert room violation tallies exactly match fresh simulator reward receipts before attributing.
"""
from pathlib import Path
import numpy as np,json
D=Path(__file__).parent
out={}
for tag in ['m1_phoenix','m4_fairbanks']:
 rows=[];base=None
 for name in ['native','diag','learn','safe','trim']:
  path=D/f'{tag}_{name}'
  if not (path/'traces.npz').exists():continue
  z=np.load(path/'traces.npz');f=z['f'];y=z['y'];m=y[:-2]>0;T=f[2:,:,10]
  assert not np.any(y[-2:] >0)
  r=json.loads((path/'result.json').read_text())
  cold=(T < 294)&m;hot=(T>297)&m
  assert [int(cold.sum()),int(hot.sum())]==r['tail'][:2]
  # Room can be affected by native controller in either arm. A direct electrical attribution
  # would require action-level forks. Only split the observed errors by time/day here.
  h=f[:-2,0,1];day=(np.arange(len(f)-2)//288)
  k=np.maximum(294-T,0)+np.maximum(T-297,0);k*=m
  bucket={}
  for d in [0,1]:
   for lo,hi in [(5,10),(10,13),(13,19),(19,24),(0,5)]:
    sel=(day==d)&(h>=lo)&(h<hi)
    bucket[f'day{d+1}_{lo:02}-{hi:02}']={'cold':int(cold[sel].sum()),'hot':int(hot[sel].sum()),'K_steps':float(k[sel].sum())}
  tt=[]; tracked=False;steps=0;ever=np.zeros(y.shape[1],bool);afternoon=np.zeros((2,2),int)
  for t in range(1,len(f)-2):
   steps=steps+1 if f[t,0,2] and f[t-1,0,2] else (1 if f[t,0,2] else 0)
   if steps==1: ever[:]=False
   if steps>=84 and f[t,0,2] and f[t,0,0]>0:ever|=(y[t-1]==0)
   if 13<=h[t]<19:
    flags=cold[t]|hot[t]
    afternoon[day[t],0]+=int((flags&~ever).sum());afternoon[day[t],1]+=int((flags&ever).sum())
  second= (day==1)&(h>=5)&(h<10)
  p0=int(k.sum(axis=0).argmax());p1=int(k[second].sum(axis=0).argmax());rooms=z['room']
  rows.append(dict(arm=name,bucket=bucket,afternoon_occupied_violations_never_and_ever_tagged=afternoon.tolist(),
    worst_occupied_cumulative_K_steps=float(k[:,p0].sum()),worst_occupied_room=str(rooms[p0]),
    next_open_05_10_worst_occupied_cumulative_K_steps=float(k[second,p1].sum()),next_open_worst_occupied_room=str(rooms[p1]),
    next_open_05_10_max_K=float(k[second].max()),next_open_total_occupied_K_steps=float(k[second].sum())))
 out[tag]=rows
(D/'time_attribution.json').write_text(json.dumps(out,indent=2))
for tag,rows in out.items():
 print(tag)
 for q in rows:
  print(q['arm'],[(p,a['cold']+a['hot'],round(a['K_steps'],2)) for p,a in q['bucket'].items() if a['cold']+a['hot']])
