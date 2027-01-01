"""Group-held-out calibration; no test-day labels in the fit model."""
import argparse,json,collections,itertools,time
from datetime import datetime
from pathlib import Path
import numpy as np
from branch_selector import BranchSelector
p=argparse.ArgumentParser();p.add_argument('bank',type=Path);p.add_argument('--out',type=Path,required=True);p.add_argument('--split',type=int,default=2016);a=p.parse_args()
a.out.mkdir(exist_ok=True,parents=True)
rows=[];errors=[];unchanged=0
for f in sorted(a.bank.glob('[0-9]*.json')):
 r=json.loads(f.read_text())
 if r.get('error'):errors.append([f.name,r['error'].splitlines()[-1]]);continue
 if r.get('features') is None:continue
 if r.get('complete'):
  q=r['frames'][-1];delta=q['delta'];peak=q['peak_extra_K']
 elif r['motifchanges']==0 and r['changed']==0:delta=[0.]*4;peak=0.;unchanged+=1
 else:continue
 rows.append(dict(step=r['step'],unit=r['unit'],mode=r['mode'],K=r['intervention_steps'],x=r['features'],y=[delta[0],max(0.,delta[3]),max(0.,peak)]))
if not rows:raise RuntimeError('no eligible rows')
train=[r for r in rows if r['step']<a.split];test=[r for r in rows if r['step']>=a.split]
def model(rows,**kw):
 x=np.array([r['x']for r in rows]);y=np.array([r['y']for r in rows])
 # floor absolute scales for normalized, quasi-constant signals rather
 # than amplifying tiny numeric variation; binary schedule flags separate.
 scale=np.maximum(np.std(x,axis=0),.035);scale[0:3]=.5
 weights=np.ones(x.shape[1]);weights[0:3]=2.;weights[3:5]=2.;weights[12:17]=2.;weights[20:23]=2.
 variants=sorted(set((r['mode'],r['K'])for r in rows))
 return dict(X=x.tolist(),Y=y.tolist(),mode=[r['mode']for r in rows],K=[r['K']for r in rows],scale=scale.tolist(),variants=variants,weights=weights.tolist(),**kw)
def eval_(b,rows):
 sel=BranchSelector(b);groups=collections.defaultdict(dict)
 for r in rows:groups[(r['step'],r['unit'])][(r['mode'],r['K'])]=r
 wins=0;selected=0;covered=0;loss=0.;oracle=0.;peak=0;harms=0
 for group in groups.values():
  x=next(iter(group.values()))['x'];k=sel.choose(x)
  oracle+=min(0.,min(r['y'][0]for r in group.values()))
  if k is None:continue
  selected+=1
  if k not in group:continue
  covered+=1;v=group[k]['y'];loss+=v[0];wins+=v[0]<0.;harms+=v[2]>.35;peak=max(peak,v[2])
 return dict(groups=len(groups),selected=selected,covered=covered,wins=wins,loss_delta=loss,oracle_delta=oracle,peak_extra_K=peak,harms=harms)
# Tune on leave-day-out groups in first week only. The chronological second
# week is an evaluation, never used to choose the initial deployed ranker.
trials=[]
inv=Path(__file__).parent.parent/'attempt_5/compute.json'
cutoff=datetime.fromisoformat(json.loads(inv.read_text())['absolute_deadline_utc']).timestamp()-90 if inv.is_file() else float('inf')
for k,rad,pen,gain in itertools.product((8,16,24),(0.85,1.3,1.8),(.65,1.4),(.00005,.00035)):
 if time.time()>cutoff:break
 kw=dict(k=k,radius=rad,penalty=pen,min_gain=gain,min_support=4,max_peak=.35,cooldown=36)
 cv=[]
 days=sorted(set(r['step']//288 for r in train))
 for day in days:
  fit=[r for r in train if r['step']//288!=day];hold=[r for r in train if r['step']//288==day]
  if len(fit)>15:cv.append(eval_(model(fit,**kw),hold))
 if not cv:continue
 # Missing branches are not silently credited; penalize harms strongly.
 score=sum(v['loss_delta']+.025*v['harms']for v in cv)
 trials.append(dict(params=kw,cv=cv,score=score,covered=sum(x['covered']for x in cv)))
trials.sort(key=lambda q:(q['score'],-q['covered']))
if not trials:raise RuntimeError('not enough grouped support')
best=trials[0]['params'];b=model(train,**best)
(a.out/'fit_week1.json').write_text(json.dumps(b,separators=(',',':')))
# Additional development variant fit to all available retrospective data;
# explicitly same-building calibration, not chronological holdout.
(a.out/'fit_all_development.json').write_text(json.dumps(model(rows,**best),separators=(',',':')))
counts=collections.defaultdict(list)
for r in rows:counts[(r['mode'],r['K'])].append(r['y'])
summary=[]
for (m,K),v in sorted(counts.items()):
 v=np.array(v);summary.append(dict(mode=m,K=K,total=len(v),nonzero=int((abs(v[:,0])>1.e-9).sum()),wins=int((v[:,0]<-1.e-9).sum()),delta=float(v[:,0].sum()),median=float(np.median(v[:,0])),peak=float(v[:,2].max())))
receipt=dict(rows=len(rows),train=len(train),test=len(test),unchanged=unchanged,errors=errors,variants=summary,best=trials[0],test_results=eval_(b,test)if test else None,notes='Same Singapore 7 development scenario. No absolute date, room identity, evaluator loss, hidden occupancy or future reading at live inference. Labels paired against identical native continuation.')
(a.out/'receipt.json').write_text(json.dumps(receipt,indent=2))
(a.out/'cross_validation.json').write_text(json.dumps(trials,indent=2))
print(json.dumps({k:v for k,v in receipt.items()if k not in ('errors','variants','best')},indent=2))
