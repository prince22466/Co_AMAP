import os
"""Reconstruct prior V68 and fitted posterior evidence on untouched *native traces*; C8 not used."""
import json,sys,numpy as np
from pathlib import Path
from types import SimpleNamespace
from make_candidate import ns
from fit import fit,extracted,export
sys.path.insert(0,os.environ['CO_AMAP_ROOT'])
from Co_Kaggle.g8.rl.common import simulator as sim
pc=sim.load_controller(68,path=(Path(os.environ['CO_AMAP_ROOT'])/'Co_Kaggle/g8/submissions/submission-nb - Version 68.ipynb'))
Dep=pc.__init__.__globals__['AdaptiveSafeOccupancy'];result={}
paths=sys.argv[1:]; groups={p:extracted(p) for p in paths}
for p in paths:
 m=fit([row for k,rec in groups.items() if k!=p for row in rec]);model=export(m)
 tr=np.load(p);f,y=tr['f'],tr['y'];N=y.shape[1];r=ns['RoomDepartureBelief']();dep=None;steps=0;peak=0;full=False;a=SimpleNamespace();ls=[];q=json.loads(Path('calibration.json').read_text())['threshold']
 for t,xx in enumerate(f):
  people,hour,now=xx[0,:3];a.ctx_hod=hour;steps=steps+1 if now else 0;peak=max(peak,people) if now else peak
  if now and steps>=72 and people>0:full=True
  cap=1 if full and .65*N<=peak<=N+.5 else (3 if peak>2*N+.5 else 2)
  a._inferred_room_cap=lambda:cap;a.departures=True if steps>=84 and people>0 and now else None
  if a.departures:
   if dep is None:dep=Dep(N,room_cap=cap,headcount_guard=True,adaptive=True)
   v=dep.update(people,xx[:,3],xx[:,9].astype(bool),cap)
  else:dep=None;v=np.zeros(N,bool)
  lv=r.step(a,bool(now),people,xx,model)>q
  if a.departures:
   for raw,modelpos,target in zip(v,lv,y[t]):ls.append((raw,modelpos,target))
 rows=np.array(ls);ist=rows[:,2]==0;raw=rows[:,0]>0;lear=rows[:,1]>0
 result[p]={}
 for name,mask in [('native',raw),('learn',lear),('union',raw|lear),('new_only',lear&~raw)]:
  result[p][name]={'flag':int(mask.sum()),'true_empty':int((mask&ist).sum()),'false':int((mask&~ist).sum()),'empty_total':int(ist.sum())}
print(json.dumps(result,indent=2));Path('native_and_new_coverage.json').write_text(json.dumps(result,indent=2))
