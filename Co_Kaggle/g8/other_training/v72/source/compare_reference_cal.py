"""Frozen baseline comparison on approved initial-reference CAL only.
No refitting, threshold adjustment, holdout loading, or model selection.
"""
import argparse,json,math,sys
from pathlib import Path
import numpy as np
import train_occupancy_v72 as T
from occupancy_model import CausalFeatures,OccupancyInference,condition_counts,normalized
ROOT=Path(__file__).parent
PRIORS={'stock':'f88decb72d171ebd3d97500de7a837f3ddee4284cc2a7e9fd54156349ef25f62','augmented':'bb82cfd9956942d0692a2389875de63f988e31d766d3320730550ca08400dcaa','expanded':'59b4a7869b9c360e9ce3393fb66a943668741f0537f1f8d0dc7a1dafec7799f6'}
REF_MODEL='d142f523a3d0d083a1399533acc426abb56fe670a12578318b43bebf993e76e9'
EVENT_SOURCE='3ca2c50ba656d693d1e3be4c115106bda432a19d1325f2aaffeab748afdd290f'
HAZARD_SOURCE='e23b57a73aa20f92906b35b4a3fa04d8ba85a0a220bc7295cc36fa3ed9eb0a47';HAZARD_MODEL='b1c685cec0b6b75a9437528b2488442a333dccf1692dd1c00e8905371ef23508'

def count_baseline(a,feat,X,S,EX,ES,total,direct,LearnedEventFilter):
 p=[];f=[];ok=[]
 if feat=='event':
  m=LearnedEventFilter(a);mix=float(a['future_direct_mix'])
  for i,N in enumerate(total):q,v,b=m.step(EX[i],N,ES[i],reset=i==0);p.append(q);f.append((1-mix)*v+mix*direct[i]);ok.append(b)
 elif feat=='persistence':
  A=np.asarray(a['transition'],float);K=A.shape[-1]-1;R=X.shape[1];pr=None;prN=None
  for N in total:
   if pr is None:q=np.full((R,K+1),1/(K+1))
   else:delta=N-prN if prN is not None else 0;di=0 if delta<-.5 else 2 if delta>.5 else 1;q=pr@A[di]
   c=condition_counts(q,N);b=c is not None;c=c if b else normalized(q);p.append(c);f.append(c.copy());ok.append(b);pr=c;prN=N if math.isfinite(float(N)) else None
 else:
  m=OccupancyInference(a);data=X if feat=='x' else S
  for i,N in enumerate(total):q,v,b=m.step(data[i],N,reset=i==0);p.append(q);f.append(v);ok.append(b)
 return np.asarray(p),np.asarray(f),np.asarray(ok,bool)

def main():
 p=argparse.ArgumentParser(description=__doc__);p.add_argument('--manifest',type=Path,required=True);p.add_argument('--data-root',type=Path,required=True);p.add_argument('--reference-model',type=Path,required=True);p.add_argument('--prior-dir',type=Path,required=True);p.add_argument('--hazard-dir',type=Path,required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args();assert not a.out.exists()
 assert T.sha(a.reference_model)==REF_MODEL and T.sha(a.prior_dir/'event_filter.py')==EVENT_SOURCE and T.sha(a.hazard_dir/'hazard_features.py')==HAZARD_SOURCE and T.sha(a.hazard_dir/'H1/model.json')==HAZARD_MODEL
 sys.path[:0]=[str(a.prior_dir),str(a.hazard_dir)];from event_filter import EventFeatures,LearnedEventFilter;from hazard_features import HazardFeatures
 m=T.read(a.reference_model);models={}
 for k,h in PRIORS.items():q=a.prior_dir/f'final-{k}'/'model.json';assert T.sha(q)==h;models[k]=T.read(q)
 hm=T.read(a.hazard_dir/'H1/model.json');_,plans=T.approved_plans(a.manifest);results=[]
 for plan in plans:
  e=T.raw_episode(a.data_root,plan);y=e['count_now'];future=e['count_action'];total=e['total'];shape=y.shape;service=np.broadcast_to(e['service'][:,None],shape);positive=np.broadcast_to((total>0)[:,None],shape);native=e['native_vacant'];scopes={'all':np.ones(shape,bool),'nonempty':positive,'native_service':service};joint=np.where((y==0)&(future==0),0.,1.);RF=list(T.ROOM_FEATURES);GF=list(T.GLOBAL_FEATURES)
  b=CausalFeatures(RF,GF);ev=EventFeatures(RF,GF);hb=HazardFeatures(RF,GF);xx=[];ss=[];ee=[];es=[];hs=[]
  # Prior models retain their original legacy feature inputs/thresholds, unlike
  # V72 independent model. This is diagnostic comparator only.
  for t,(X,G,V,W) in enumerate(zip(e['X'],e['global_X'],e['X_valid'],e['global_valid'])):
   z,s=b.one(X,V,G,W,reset=t==0);q,ok=ev.one(X,V,G,W,reset=t==0);xx.append(z);ss.append(s);ee.append(q);es.append(ok)
  X,S,EX,ES=map(np.asarray,(xx,ss,ee,es));out={'id':plan['id'],'scenario':plan['scenario'],'variants':{},'native':{k:{'action':T.binary_metrics(native,future,w),'joint':T.binary_metrics(native,joint,w)} for k,w in scopes.items()}}
  for v,model in models.items():
   K=model['artifact_count_max'];res={};df=None
   for f in ('x','schedule','event','persistence'):
    ar=model['persistence'] if f=='persistence' else model['models'][f];q,r,ok=count_baseline(ar,f,X,S,EX,ES,total,df,LearnedEventFilter)
    if f=='x':df=r
    z=np.minimum(q[...,0],r[...,0]);ready=ok[:,None];direct=ready&(z>=ar['threshold'])&service;inter=native&(~(ready&service)|(z>=ar['native_intersection_threshold']));expect=q@np.arange(K+1);future_expect=r@np.arange(K+1)
    res[f]={'K':K,'conditioned_ticks':int(ok.sum()),'unconditioned_ticks':int((~ok).sum()),'fixed_thresholds':{k:ar[k] for k in ('threshold','native_intersection_threshold','coverage_threshold')},'scopes':{}}
    for k,w in scopes.items():
     pr={'direct':T.binary_metrics(direct,future,w),'direct_joint':T.binary_metrics(direct,joint,w),'native_intersection_operational':T.binary_metrics(inter,future,w),'native_intersection_runs':T.runs(inter,future,w),'raw_count_MAE_now':float(np.abs(expect[w]-y[w]).mean()) if w.any() else None,'raw_count_MAE_action':float(np.abs(future_expect[w]-future[w]).mean()) if w.any() else None,'now_vacancy':T.probability_metrics(q[...,0],y==0,w),'action_vacancy':T.probability_metrics(r[...,0],future==0,w),'actual_count_gt_K':int((w&(y>K)).sum()),'unconditioned_room_ticks':int((w&~ready).sum())};res[f]['scopes'][k]=pr
   out['variants'][v]=res
  # Building-level persistence/calendar baselines are explicit separate
  # probability definitions, not fabricated native learned hazard outputs.
  op=np.zeros(len(total),bool);opok=np.zeros(len(total),bool)
  for t in range(len(total)-6):
   if total[t]==0:opok[t]=True;op[t]=bool((total[t+1:t+7]>0).any())
  preva=m['training_history']['final_all_fit']['fit_class_prevalence'][4];out['opening_baselines']={'constant_initial_FIT_prevalence':T.probability_metrics(np.full(len(total),preva),op,opok),'never_open':T.probability_metrics(np.zeros(len(total)),op,opok),'raw_schedule_soon':T.probability_metrics(e['context']['raw_schedule_soon'].astype(float),op,opok),'building_action_persistence':T.probability_metrics((total>0).astype(float),future.sum(axis=1)>0,np.ones(len(total),bool))}
  results.append(out);print(plan['id'],'frozen baseline comparisons complete',flush=True)
 T.write(a.out,{'scope':'Initial V71/V68-equivalent reference calibration only, exact prior frozen families and thresholds; no model refit, threshold adjustment, selection or acceptance access','reference_model_sha256':REF_MODEL,'prior_model_sha256':PRIORS,'opening_baseline_scope':'causal persistence/schedule or frozen initial FIT prevalence; no fitted comparator on CAL','rows':results});print('comparison sha',T.sha(a.out))
if __name__=='__main__':main()
