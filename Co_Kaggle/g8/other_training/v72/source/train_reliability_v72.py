"""One predeclared FIT-only cross-fitted reliability experiment; no acceptance data loader.
Each OOF primary count filter excludes the complete geometry/weather trajectory.
Regularization chosen by leave-reliability-fold-out rank safety on FIT only;
CAL solely calibrates probability and sets the empirical zero-joint-false threshold.
"""
import argparse
from pathlib import Path
import numpy as np
from sklearn.metrics import average_precision_score
import train_occupancy_v72 as T
import train_filter_v72 as TF
from occupancy_model_v72_filter import LearnedStateFilter, logits_linear, filter_predict
from occupancy_model_v72_reliability import RELIABILITY_FORMAT, RELIABILITY_NAMES, ReliabilityFeatures
from occupancy_model_v72 import v72_admission, v72_calibrate
FOLDS=(('tr01','tr05','tr09'),('tr02','tr06','tr07'),('tr03','tr04','tr08'))
CS=(.01,.1,1.)
BASE_SHA='e377df4debf9ffdeea12afe04df774ec3b6faa27d9febbedcffda0e167621ef9'

def sources():return {**TF.verify_sources(),**{k:T.sha(Path(__file__).with_name(k)) for k in ('occupancy_model_v72_reliability.py','train_reliability_v72.py')}}
def infer(model,e):
 m=LearnedStateFilter(model);rf=ReliabilityFeatures();xx=[];mask=[];raw={k:[] for k in ('pn','pa','pj','mu','fu')}
 for event,es,ct,N,ok in zip(e['events'],e['event_supported'],e['context'],e['total'],e['supported']):
  v,x=rf.step(m,event,es,ct,N,ok);good=x is not None;mask.append(good);R=len(event);xx.append(x if good else np.zeros((R,len(RELIABILITY_NAMES)),np.float32))
  for k,key in (('pn','p0_raw'),('pa','p_action_raw'),('pj','p_joint_raw'),('mu','count_now'),('fu','count_action')):raw[k].append(v[key] if good else np.zeros(R))
 out={k:np.asarray(z) for k,z in raw.items()};out['supported']=np.asarray(mask,bool);out['X']=np.asarray(xx,np.float32);return out

def labels(e):return (e['now']==0)&(e['action']==0)
def eligible(e,o,service=False):return np.broadcast_to(((e['service'] if service else e['total']>0)&o['supported'])[:,None],e['now'].shape)&e['event_supported']
def fit(es,O,C):
 X=[];Y=[];W=[]
 for e in es:
  o=O[e['plan']['id']];m=eligible(e,o);x=o['X'][m];y=labels(e)[m].astype(int)
  if len(y):X.append(x);Y.append(y);W.append(np.full(len(y),1./len(y)))
 return TF.logistic(np.concatenate(X),np.concatenate(Y),np.concatenate(W),C=C)
def rank(p,y,m):
 z=np.asarray(p)[m];q=y[m];n=len(q);order=np.lexsort((np.random.default_rng(731221).random(n),-z));out={'room_ticks':n,'joint_AP':float(average_precision_score(q,z)) if 0<q.sum()<n else None,'Brier':float(np.square(q-z).mean()) if n else None}
 for fraction in (.05,.10,.25):
  b=int(np.floor(fraction*n));f=int((~q[order[:b]]).sum()) if b else 0;out[str(fraction)]={'budget':b,'false_joint':f,'true_joint':b-f,'false_fraction':f/b if b else None}
 return out

def sigmoid(z):return 1./(1.+np.exp(-np.clip(z,-60,60)))
def fit_stage(a,fp,base):
 train=[TF.prep(a.data_root,p) for p in fp];O={};oof_provenance=[]
 for fold in FOLDS:
  sub=[e for e in train if e['plan']['id'] not in fold];held=[e for e in train if e['plan']['id'] in fold];m={**TF.fit(sub),'likelihood_strength':base['likelihood_strength']};oof_provenance.append({'fit_ids':[e['plan']['id'] for e in sub],'held_ids':list(fold),'primary_model':m})
  for e in held:
   ident=e['plan']['id'];O[ident]=infer(m,e);print('OOF primary',ident,'room-ticks',e['now'].size,flush=True)
 table=[]
 for C in CS:
  rows=[]
  for fold in FOLDS:
   sub=[e for e in train if e['plan']['id'] not in fold];held=[e for e in train if e['plan']['id'] in fold];m=fit(sub,O,C)
   for e in held:
    ident=e['plan']['id'];o=O[ident];r=eligible(e,o);y=labels(e);p=sigmoid(logits_linear(m,o['X'])[...,0]);s=np.minimum(np.minimum(o['pn'],o['pa']),o['pj']);rows.append({'id':ident,'reliability':rank(p,y,r),'primary_raw_min':rank(s,y,r)})
  mac=float(np.mean([r['reliability']['0.1']['false_fraction'] for r in rows]));ap=float(np.mean([r['reliability']['joint_AP'] for r in rows]));table.append({'C':C,'macro_matched_10pct_false_fraction':mac,'macro_AP':ap,'groups':rows});print('reliability FIT rank',C,mac,ap,flush=True)
 best=min(table,key=lambda z:(z['macro_matched_10pct_false_fraction'],-z['macro_AP'],z['C']));m=fit(train,O,best['C']);artifact={'format':RELIABILITY_FORMAT,'manifest_sha256':T.sha(a.manifest),'base_filter_sha256':T.sha(a.base_filter),'base_filter':base,'reliability_feature_names':list(RELIABILITY_NAMES),'reliability_model':m,'FIT_internal_selection':{'criteria':'equal trajectory macro joint false fraction at 10% matched eligible positive aggregate coverage, tie larger AP then smaller C','selection_c':best['C'],'table':table,'oof_primary_models':oof_provenance,'caveat':'Primary strength previously selected on FIT; cross-fitted model input predictions exclude full held trajectory, not independent test. Secondary leave-fold-out check shares other OOF fitted models, so only model-selection diagnostic.'},'fit_input_hashes':{e['plan']['id']:e['source_hashes'] for e in train},'source_hashes':sources(),'training_reference_scope':'initial V71/V68-equivalent FIT only','training_reference_notebook_sha256':T.V71_SHA,'calibration_accessed':False,'acceptance_accessed':False}
 T.write(a.out/'fit_model_uncalibrated.json',artifact);print('FIT freeze',T.sha(a.out/'fit_model_uncalibrated.json'),best['C'],flush=True)

def calibrate_stage(a,cp,base):
 z=T.read(a.frozen_fit);T.ensure(z['format']==RELIABILITY_FORMAT and z['source_hashes']==sources() and z['manifest_sha256']==T.sha(a.manifest) and z['base_filter_sha256']==T.sha(a.base_filter) and z['base_filter']==base and not z['calibration_accessed'] and not z['acceptance_accessed'],'wrong FIT freeze');cal=[TF.prep(a.data_root,p) for p in cp];raw=[infer(base,e) for e in cal];L=[];rows=[]
 for e,o in zip(cal,raw):
  l=logits_linear(z['reliability_model'],o['X'])[...,0];m=eligible(e,o);y=labels(e);L.append(l);n=int(m.sum());rows.append((l[m],y[m],np.full(n,1./n)))
 z['reliability_calibration']=T.platt(rows);S=[v72_calibrate(l,z['reliability_calibration']) for l in L];false_scores=[]
 for e,o,s in zip(cal,raw,S):false_scores.extend(s[eligible(e,o,True)&~labels(e)].tolist())
 th=float(np.nextafter(max(false_scores),np.inf)) if false_scores else 0.;z['admission_threshold']=th;reports=[]
 for e,o,s in zip(cal,raw,S):
  p=TF.predictions(base,e,o,base['admission_score_mode'],base['admission_threshold']);base_p=p.copy();p['score']=s;p['admit']=np.asarray([v72_admission(x,N,th,ok) for x,N,ok in zip(s,e['total'],o['supported'])])&e['event_supported'];case={**e,'supported':o['supported']};r=T.metrics(z,case,p);m=eligible(e,o,True);y=labels(e);r['reliability_probability_service']=T.probability_metrics(s,y,m);r['matched_service_rank']={'reliability':rank(s,y,m),'primary_filter':rank(base_p['score'],y,m)}
  r['primary_filter_same_threshold_metrics']=T.metrics(base,case,base_p)['scopes']['native_service'];
  # Descriptive maximum false: no new feature selection using these outcomes.
  fmask=m&~y;fm=float(s[fmask].max()) if fmask.any() else None;near=fmask&(s>=th-np.finfo(float).eps*4);r['max_false_diagnostic']={'max_false_score':fm,'false_near_frozen_threshold':int(near.sum()),'already_occupied_now':int((near&(e['now']>0)).sum()),'new_action_arrival_now_empty':int((near&(e['now']==0)&(e['action']>0)).sum())};reports.append(r)
 true=sum(x['scopes']['native_service']['learned_joint']['true'] for x in reports);false=sum(x['scopes']['native_service']['learned_joint']['false'] for x in reports);groups=sum(x['scopes']['native_service']['learned_joint']['true']>0 for x in reports);z['calibration_admission_summary']={'true_joint_vacancy_admissions':true,'false_joint_vacancy_admissions':false,'scenario_groups_nonzero_true':groups,'positive_coverage_calibration_gate':bool(true>0 and false==0 and groups>=2),'threshold_frozen_on_cal_only':True};z['cal_input_hashes']={e['plan']['id']:e['source_hashes'] for e in cal};z['fit_checkpoint_sha256']=T.sha(a.frozen_fit);z['calibration_accessed']=True;T.write(a.out/'model.json',z);T.write(a.out/'calibration_metrics.json',reports);print('CAL checkpoint',T.sha(a.out/'model.json'),z['calibration_admission_summary'],flush=True)

def main():
 p=argparse.ArgumentParser(description=__doc__);p.add_argument('--manifest',type=Path,required=True);p.add_argument('--data-root',type=Path,required=True);p.add_argument('--out',type=Path,required=True);p.add_argument('--stage',choices=('fit','calibrate'),required=True);p.add_argument('--base-filter',type=Path,required=True);p.add_argument('--frozen-fit',type=Path);a=p.parse_args();T.ensure(T.sha(a.base_filter)==BASE_SHA,'unapproved base filter');base=T.read(a.base_filter);fp,cp=T.approved_plans(a.manifest);a.out.mkdir(parents=True,exist_ok=False)
 if a.stage=='fit':fit_stage(a,fp,base)
 else:calibrate_stage(a,cp,base)
if __name__=='__main__':main()
