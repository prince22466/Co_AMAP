"""Group-held-out calibration; no test-day labels in the fit model."""
import argparse,json,collections,itertools,time
from datetime import datetime
from pathlib import Path
import numpy as np
from branch_selector import BranchSelector
p=argparse.ArgumentParser();p.add_argument('bank',type=Path);p.add_argument('--out',type=Path,required=True);p.add_argument('--split',type=int,default=2016);a=p.parse_args()
a.out.mkdir(exist_ok=True,parents=True)
rows=[];errors=[];unchanged=0;overnight=[];shams={};suspect=0;invalid_shams=0
for f in sorted(a.bank.glob('[0-9]*-sham-0.json')):
 r=json.loads(f.read_text());fr=r['frames'][-1] if r.get('complete') and r.get('frames') else None
 # Forked numerical-library execution can differ by one float32 ULP in
 # public room temperature. Require physically tiny sham discrepancy and
 # subtract its actual loss rather than assuming byte-identical commands.
 if fr is None or abs(fr['delta'][0])>2e-5 or fr['terminal_temp_difference_K']>.001 or fr['peak_extra_K']>.001:
  invalid_shams+=1;shams[(r['step'],r['unit'])]=None
 else:shams[(r['step'],r['unit'])]=fr
for f in sorted(a.bank.glob('[0-9]*.json')):
 r=json.loads(f.read_text())
 if r.get('error'):errors.append([f.name,r['error'].splitlines()[-1]]);continue
 if r['mode']=='sham':continue
 sham=shams.get((r['step'],r['unit']))
 if shams and sham is None:suspect+=1;continue
 if r.get('features') is None:continue
 horizon=r.get('horizon',36)
 if r.get('complete'):
  q=r['frames'][-1];delta=q['delta'];peak=q['peak_extra_K']
  if horizon>36:
   short=next((v for v in r['frames']if v['steps']==36),None)
   if short is not None:overnight.append(dict(short_delta=short['delta'][0],long_delta=delta[0],horizon=horizon,mode=r['mode']))
   # Train the matched 36-step label only; overnight is separately reported
   # because the sham continuation was not simulated to the longer horizon.
   if sham is not None:
    if short is None:suspect+=1;continue
    q=short;delta=q['delta'];peak=q['peak_extra_K'];horizon=36
  if sham is not None:delta=(np.array(delta)-np.array(sham['delta'])).tolist();peak=max(0.,peak-sham['peak_extra_K'])
  if r.get('motifchanges',0)==0:
   if abs(delta[0])>2e-5 or q['terminal_temp_difference_K']>.001:suspect+=1;continue
   delta=[0.]*4;peak=0.;unchanged+=1
 elif r['motifchanges']==0 and r['changed']==0:delta=[0.]*4;peak=0.;unchanged+=1
 else:continue
 rows.append(dict(step=r['step'],end_step=r['step']+horizon if r.get('complete') else r['step']+r['intervention_steps'],unit=r['unit'],mode=r['mode'],K=r['intervention_steps'],x=r['features'],y=[delta[0],max(0.,delta[3]),max(0.,peak)]))
if not rows:raise RuntimeError('no eligible rows')
train=[r for r in rows if r['end_step']<=a.split];test=[r for r in rows if r['step']>=a.split]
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
  fit=[r for r in train if not (r['step']<288*(day+1) and r['end_step']>288*day)];hold=[r for r in train if r['step']//288==day]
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
# A compact alternative: per-mode, phase-separated conservative leaf
# ranker. Actual paired deltas are used only during offline training.
from sklearn.tree import DecisionTreeRegressor
def tree_model(rows,depth,leaf,penalty=1.):
    trees=[]
    groups=collections.defaultdict(list)
    for r in rows:groups[(r['mode'],int(r['K']),float(r['x'][0]))].append(r)
    for (mode,K,phase),rr in groups.items():
        if len(rr)<max(12,2*leaf):continue
        X=np.array([r['x']for r in rr]);Y=np.array([r['y']for r in rr])
        m=DecisionTreeRegressor(max_depth=depth,min_samples_leaf=leaf,random_state=202701)
        m.fit(X,Y[:,0]);nodes=m.apply(X);t=m.tree_;ls={}
        for node in np.unique(nodes):
            v=Y[nodes==node];n=len(v)
            ls[str(node)]=dict(n=n,mean=float(np.mean(v[:,0])),stderr=float(np.std(v[:,0],ddof=1)/np.sqrt(n))if n>1 else 0.,win=float(np.mean(v[:,0]<-1.e-7)),comfort=float(np.mean(v[:,1])),peak=float(np.max(v[:,2])))
        trees.append(dict(mode=mode,K=K,phase=phase,n_features=X.shape[1],feature=t.feature.tolist(),threshold=t.threshold.tolist(),left=t.children_left.tolist(),right=t.children_right.tolist(),leaves=ls))
    return dict(type='leaf_ranker',trees=trees,min_gain=.00005,cooldown=36,penalty=penalty,max_peak=.35)
tree_trials=[]
for depth,leaf,penalty in itertools.product((3,5),(8,15),(.8,1.5)):
    if time.time()>cutoff:break
    cv=[]
    for day in sorted(set(r['step']//288 for r in train)):
        fit=[r for r in train if not (r['step']<288*(day+1) and r['end_step']>288*day)];hold=[r for r in train if r['step']//288==day]
        if len(fit)>15:cv.append(eval_(tree_model(fit,depth,leaf,penalty),hold))
    if cv:tree_trials.append(dict(depth=depth,leaf=leaf,penalty=penalty,score=sum(q['loss_delta']+.025*q['harms']for q in cv),covered=sum(q['covered']for q in cv)))
tree_receipt=None
if tree_trials:
    chosen=min(tree_trials,key=lambda q:(q['score'],-q['covered']))
    m=tree_model(train,chosen['depth'],chosen['leaf'],chosen['penalty'])
    (a.out/'fit_week1_tree.json').write_text(json.dumps(m,separators=(',',':')))
    allm=tree_model(rows,chosen['depth'],chosen['leaf'],chosen['penalty'])
    (a.out/'fit_all_tree.json').write_text(json.dumps(allm,separators=(',',':')))
    tree_receipt=dict(cv=chosen,holdout=eval_(m,test)if test else None,tree_count=len(m['trees']))
counts=collections.defaultdict(list)
for r in rows:counts[(r['mode'],r['K'])].append(r['y'])
summary=[]
for (m,K),v in sorted(counts.items()):
 v=np.array(v);summary.append(dict(mode=m,K=K,total=len(v),nonzero=int((abs(v[:,0])>1.e-9).sum()),wins=int((v[:,0]<-1.e-9).sum()),delta=float(v[:,0].sum()),median=float(np.median(v[:,0])),peak=float(v[:,2].max())))
receipt=dict(shams=len(shams),failed_shams=invalid_shams,excluded_suspect=suspect,rows=len(rows),train=len(train),test=len(test),split_crossing_excluded=len(rows)-len(train)-len(test),overnight_comparisons=overnight,tree_ranker=tree_receipt,unchanged=unchanged,errors=errors,variants=summary,best=trials[0],test_results=eval_(b,test)if test else None,notes='Same Singapore 7 development scenario. No absolute date, room identity, evaluator loss, hidden occupancy or future reading at live inference. Labels paired against identical native continuation.')
(a.out/'receipt.json').write_text(json.dumps(receipt,indent=2))
(a.out/'cross_validation.json').write_text(json.dumps(trials,indent=2))
print(json.dumps({k:v for k,v in receipt.items()if k not in ('errors','variants','best')},indent=2))
