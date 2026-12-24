"""Frozen offline-selected high-confidence room vacancy posterior; reproducible V68 notebook delta."""
from pathlib import Path
import numpy as np,json,os
ROOT=Path(__file__).parent
ns={}
exec((ROOT/'room_features.py').read_text()+(ROOT/'runtime.py').read_text().split('class AdaptiveBuildingActor(')[0],ns)
from fit import fit,extracted,export
def roll(path,model,th):
 z=np.load(path);f=z['f'];y=z['y'];room=n=len(y[0]);probe=ns['RoomDepartureBelief']();rows=[]
 class A: pass
 a=A();peak=0;day_steps=0;cap=2;full=False
 for t,xx in enumerate(f):
  people,hour,now=xx[0,:3];a.ctx_hod=hour;day_steps=day_steps+1 if now else 0
  if now:peak=max(peak,people)
  if now and day_steps>=72 and people>0:full=True
  cap=(1 if full and .65*n<=peak<=n+.5 else (3 if peak>2*n+.5 else 2))
  a._inferred_room_cap=lambda:cap;a.departures=1 if (day_steps>=84 and now and people>0) else None
  q=probe.step(a,bool(now),people,xx,model)
  if a.departures:
   for p,target in zip(q,y[t]):rows.append((float(p),bool(target==0)))
 s=np.asarray(rows);m=s[:,0]>th
 return dict(known=int(m.sum()),false=int((m & ~s[:,1].astype(bool)).sum()),total_empty=int(s[:,1].sum()),samples=len(s))
def write(model,q):
 d=json.loads((Path(os.environ['CO_AMAP_ROOT'])/'Co_Kaggle/g8/submissions/submission-nb - Version 68.ipynb').read_text())
 src=(ROOT/'room_features.py').read_text()+'\nV70_DEPARTURE_MODEL = '+repr(model)+'\nV70_VACANCY_Q = '+repr(float(q))+'\n'+(ROOT/'runtime.py').read_text()
 for c in d['cells']:
  if 'class TransferPolicy(' in ''.join(c['source']):c['source']=(''.join(c['source'])+'\n'+src).splitlines(keepends=True)
 (ROOT/'overlay.py').write_text(src)
 (ROOT/'candidate.ipynb').write_text(json.dumps(d,indent=1)+'\n')
if __name__=='__main__':
 import sys
 from fit import score
 paths=sys.argv[1:];G={p:extracted(p) for p in paths}; out={}
 # calibration uses *held-out layout* predictions within development. Select maximal coverage
 # of actual empty room steps with zero misclassified occupied room steps in both folds.
 for q in [.90,.95,.975,.99,.995,.999]:
  out[q]={}
  for p,e in G.items():
   m=fit([q for k,qs in G.items() if p!=k for q in qs]);out[q][p]=roll(p,export(m),q)
  print(q,out[q])
 viable=[k for k,s in out.items() if all(v['known']>0 and v['false']==0 for v in s.values())]
 model=fit([q for qs in G.values() for q in qs]); q=min(viable,default=1.0); write(export(model),q)
 (ROOT/'calibration.json').write_text(json.dumps({'cross':out,'threshold':q},indent=2))
