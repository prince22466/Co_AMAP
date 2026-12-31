"""Train/evaluate contextual macro selector using grouped leave-day-out
matched simulator branches. Training labels are not runtime inputs."""
import json,csv,glob
from pathlib import Path
import numpy as np
from macro_selector import MacroSelector,FEATURES
r=Path(__file__).parent.parent.resolve();root=r.parent.parent;bank=r/'round4/bank_18';ref=[json.loads(l)for l in open(r/'round3/flow_conf_4109/trace.jsonl')];rows=[]
for p in bank.glob('*_*.json'):
 q=json.load(p.open());
 if 'variant'in q and '36'in q['horizons']:rows.append(q)
variants=['room_light','room_medium','room_strong','economic_room','economic_joint','economic_relaxed'];by={}
for q in rows:by.setdefault(q['step'],{})[q['variant']]=q
X=[];Y=[];ph=[];days=[];steps=[];base=[];F=[];comfort=[]
for i,rq in sorted(by.items()):
 if not all(v in rq for v in variants):continue
 f=rq[variants[0]]['features'];den=sum(x['total']for x in ref[i:i+36]);assert den>0
 x=np.array([f[k]for k in FEATURES]);y=np.array([rq[v]['horizons']['36']['total']/den for v in variants]);c=np.array([rq[v]['horizons']['36']['comfort']for v in variants]);
 # Penalize substantial new worst-room excursion in offline decision label,
 # not hidden truth at inference. Reject macro with >0.3 K added peak.
 for j,v in enumerate(variants):
  if rq[v]['horizons']['36']['peak_extra_K']>.30:y[j]=max(y[j],.03)
 X.append(x);Y.append(y);ph.append(int(f['phase_close']>.5));days.append(i//288);steps.append(i);base.append(den);F.append(f);comfort.append(c)
X=np.stack(X);Y=np.stack(Y);ph=np.array(ph);days=np.array(days);base=np.array(base);steps=np.array(steps);assert len(X)>=6
# Use physically sensible minimum scales: prevents near-constant variables
# dominating distances, and supports geometry-scaled transfer later.
min_scale=np.array([.25,1.5,2.,.15,.15,.15,.12,.15,.30,.15]);
def fit(ix,k,pen,gain,rad):
 scale=np.maximum(np.std(X[ix],axis=0),min_scale)
 return dict(X=X[ix].tolist(),Y=Y[ix].tolist(),phase=ph[ix].tolist(),scale=scale.tolist(),variants=variants,k=k,penalty=pen,min_gain=gain,radius=rad)
res=[]
for k in (3,5,7):
 for pen in (.25,.5,1.):
  for gain in (.001,.003,.006):
   d=[];names=[]
   for day in np.unique(days):
    ix=days!=day;sel=MacroSelector(fit(ix,k,pen,gain,1.5))
    for i in np.flatnonzero(~ix):
     n=sel.choose(F[i]);j=variants.index(n)if n else -1;d.append((int(i),float(Y[i,j]*base[i])if j>=0 else 0.));names.append(n or 'native')
   vals=np.array([v for _,v in d]);res.append(dict(k=k,penalty=pen,min_gain=gain,selected=sum(n!='native'for n in names),wins=int(np.sum(vals<0)),sum_delta=float(vals.sum()),worst=float(vals.max()),choices=names,by_state=d))
# Favor simple conservative rule, not the most tuned result on small data.
rank=sorted(res,key=lambda q:(q['sum_delta']+2*max(0.,q['worst']-.005),q['selected']))
champ=rank[0];fixed={v:float(np.sum(Y[:,j]*base))for j,v in enumerate(variants)};oracle=float(np.sum(np.minimum(0.,Y.min(1))*base));trainall=fit(np.ones(len(X),bool),champ['k'],champ['penalty'],champ['min_gain'],1.5)
# No exact date or step ids in runtime artifact. Report heldout day diagnostics separately.
(r/'round4/macro_selector.json').write_text(json.dumps(trainall,indent=2));(r/'round4/macro_selector_receipt.json').write_text(json.dumps({'states':len(X),'steps':steps.tolist(),'days':len(np.unique(days)),'fixed_sum_deltas':fixed,'oracle_sum_delta':oracle,'selected_cv':champ,'other_cv':rank[1:]},indent=2));print('states',len(X),'fixed',fixed,'oracle',oracle,'select',champ,flush=True)
