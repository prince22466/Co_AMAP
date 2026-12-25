"""FIT-only learned occupancy change likelihood + variable-support Bayesian filter.
Three distinct likelihood strengths and two direct admission scores are ranked
on held internal FIT groups only. Acceptance loader deliberately absent.
"""
import argparse,math,sys
from pathlib import Path
import numpy as np
from sklearn.linear_model import LogisticRegression,PoissonRegressor
from sklearn.metrics import average_precision_score
import train_occupancy_v72 as T
from occupancy_model_v72_filter import (V72_FILTER_FORMAT,FilterFeatures,LearnedStateFilter,state_features,logit,filter_predict,logits_linear)
from occupancy_model_v72 import v72_admission,v72_calibrate
STRENGTHS=(0.,.5,1.);MODES=('joint','min')

def prep(root,p):
 e=T.raw_episode(root,p);b=FilterFeatures();events=[];valid=[];contexts=[];supported=[]
 for X,G,V,W,rn,rs in zip(e['X'],e['global_X'],e['X_valid'],e['global_valid'],e['context']['raw_schedule_now'],e['context']['raw_schedule_soon']):
  x,v,c,N,ok=b.step(X,G,V,W,(rn,rs));events.append(x);valid.append(v);contexts.append(c);supported.append(ok)
 y=e['count_now'];future=e['count_action'];op=np.zeros(len(y),bool);opok=np.zeros(len(y),bool)
 for t in range(len(y)-6):
  if e['total'][t]==0:opok[t]=True;op[t]=bool((e['total'][t+1:t+7]>0).any())
 return {'plan':p,'events':np.asarray(events,np.float32),'event_supported':np.asarray(valid,bool),'context':np.asarray(contexts,np.float32),'supported':np.asarray(supported,bool),'now':y,'action':future,'total':e['total'],'opening':op,'opening_valid':opok,'service':e['service'],'native':e['native_vacant'],'source_hashes':e['source_hashes']}

def design(es,kind):
 X=[];D=[];weights=[]
 for e in es:
  y=e['now'];z=e['action'];c=e['context'];Tn,R=y.shape
  if kind=='event':a=e['events'][2:];d=y[1:-1]-y[:-2];m=e['event_supported'][2:]&T.integer_y(y[1:-1])&T.integer_y(y[:-2]);x=a[m];v=d[m]
  elif kind=='transition':a=state_features(c[:-1],y[:-1]);d=y[1:]-y[:-1];m=T.integer_y(y[:-1])&T.integer_y(y[1:]);x=a[m];v=d[m]
  elif kind=='future':a=state_features(c,y);d=z-y;m=T.integer_y(y)&T.integer_y(z);x=a[m];v=d[m]
  elif kind=='opening':m=e['opening_valid'];x=c[m].mean(1);v=e['opening'][m].astype(float)
  else:raise ValueError(kind)
  if len(v):X.append(x);D.append(v);weights.append(np.full(len(v),1./len(v),float))
 return np.concatenate(X),np.concatenate(D),np.concatenate(weights)

def standard(X,w):
 w=w/w.sum();mu=np.sum(w[:,None]*X,axis=0);sd=np.sqrt(np.maximum(np.sum(w[:,None]*np.square(X-mu),axis=0),0));sd=np.where(sd>1e-5,sd,1.);return mu,sd,np.clip((X-mu)/sd,-8.,8.)
def logistic(X,y,w,C=.2):
 mu,sd,z=standard(X,w);m=LogisticRegression(C=C,max_iter=400,solver='lbfgs',random_state=731221);m.fit(z,y,sample_weight=w*len(w)/w.sum());T.ensure(int(m.n_iter_[0])<400,'logistic convergence failed');return {'mean':mu.tolist(),'std':sd.tolist(),'coef':m.coef_.tolist(),'intercept':m.intercept_.tolist(),'classes':m.classes_.tolist(),'iterations':int(m.n_iter_[0])}
def poisson(X,y,w):
 # Empirical smoothed magnitude (shifted Poisson); positive mass at all finite
 # values, no hard count cap. Learn feature dependence only if identifiable.
 base=float((np.average(y,weights=w)*len(y)+.5)/(len(y)+1)) if len(y) else .5
 if len(y)<20 or np.ptp(y)==0:return {'constant':max(base,1e-6),'n':len(y),'mean_shifted_count':base,'feature_dependent':False}
 mu,sd,z=standard(X,w);m=PoissonRegressor(alpha=1.0,max_iter=200,tol=1e-6);m.fit(z,y,sample_weight=w*len(w)/w.sum());return {'mean':mu.tolist(),'std':sd.tolist(),'coef':m.coef_.tolist(),'intercept':float(m.intercept_),'iterations':int(m.n_iter_),'n':len(y),'mean_shifted_count':base,'feature_dependent':True}

def fit_model(es,kind):
 X,d,w=design(es,kind)
 if kind=='opening':return logistic(X,d.astype(int),w,C=.1)
 y=(np.sign(d)+1).astype(int);raw=np.bincount(y,weights=w,minlength=3);raw=raw/raw.sum();weighted=w.copy()
 if kind=='event':weighted=w/np.sqrt(np.maximum(raw[y],1e-5)) # learned empirical class-prior correction in likelihood
 fitted=np.bincount(y,weights=weighted,minlength=3);fitted=(fitted+1e-8)/(fitted.sum()+3e-8)
 classes=logistic(X,y,weighted);mag={}
 for sign,key in ((0,'negative'),(2,'positive')):
  m=y==sign;v=np.abs(d[m])-1;mag[key]=poisson(X[m],v,w[m])
 return {'sign':classes,'negative_magnitude':mag['negative'],'positive_magnitude':mag['positive'],'negative_base_rate':max(1e-6,float(mag['negative']['mean_shifted_count'])),'positive_base_rate':max(1e-6,float(mag['positive']['mean_shifted_count'])),'weighted_sign_prior':fitted.tolist(),'unweighted_sign_prior':raw.tolist(),'fit_rows':len(y),'fit_sign_counts':np.bincount(y,minlength=3).tolist()}

def fit(es):return {k+'_model':fit_model(es,k) for k in ('event','transition','future','opening')}
def infer_raw(model,e,strength):
 m=LearnedStateFilter({**model,'likelihood_strength':strength});vals=[];support=[];mu=[];fu=[];pn=[];pa=[];pj=[];R=e['now'].shape[1]
 for event,es,ct,N,ok in zip(e['events'],e['event_supported'],e['context'],e['total'],e['supported']):
  out=m.step_prepared(event,es,ct,N,ok);good=bool(out is not None and out['conditioning_supported']);support.append(good)
  if out is None:zeros=np.zeros(R);pn.append(zeros);pa.append(zeros);pj.append(zeros);mu.append(zeros);fu.append(zeros)
  else:pn.append(out['p0_raw']);pa.append(out['p_action_raw']);pj.append(out['p_joint_raw']);mu.append(out['count_now']);fu.append(out['count_action'])
 return {'pn':np.asarray(pn),'pa':np.asarray(pa),'pj':np.asarray(pj),'mu':np.asarray(mu),'fu':np.asarray(fu),'supported':np.asarray(support,bool)}

def rank_metrics(raw,e):
 y=(e['now']==0)&(e['action']==0);scope=np.broadcast_to((e['total'][:,None]>0)&raw['supported'][:,None],y.shape);out={}
 for mode in MODES:
  s=raw['pj'] if mode=='joint' else np.minimum(np.minimum(raw['pn'],raw['pa']),raw['pj']);z=s[scope];q=y[scope];budget=int(np.floor(.10*len(q)));order=np.lexsort((np.random.default_rng(731221).random(len(q)),-z));false=int((~q[order[:budget]]).sum()) if budget else 0;out[mode]={'budget':budget,'false_joint':false,'false_fraction':false/max(1,budget),'joint_AP':float(average_precision_score(q,z)) if 0<q.sum()<len(q) else 0.,'supported_ticks':int(raw['supported'].sum())}
 return out

def verify_sources():return {k:T.sha(Path(__file__).with_name(k)) for k in ('train_filter_v72.py','occupancy_model_v72_filter.py','event_filter.py','occupancy_model.py','occupancy_model_v72.py','train_occupancy_v72.py','spec.py')}
def predictions(artifact,e,raw,mode,th):
 cal=artifact['calibration'];pn=v72_calibrate(logit(raw['pn']),cal['vacant_now']);pa=v72_calibrate(logit(raw['pa']),cal['vacant_action']);pj=v72_calibrate(logit(raw['pj']),cal['vacant_joint']);pn=np.where(e['total'][:,None]==0,1.,pn);score=pj if mode=='direct_joint' else np.minimum(np.minimum(pn,pa),np.minimum(pj,raw['pn']));ad=np.stack([v72_admission(s,N,th,ok) for s,N,ok in zip(score,e['total'],raw['supported'])]);ad&=e['event_supported'];op=v72_calibrate(logits_linear(artifact['opening_model'],e['context'].mean(1))[:,0],cal['opening_within_30m']);return {'now':pn,'action':pa,'joint':pj,'dm':raw['pn'],'expected_now':raw['mu'],'expected_action':raw['fu'],'score':score,'admit':ad,'building':(e['total']>0).astype(float),'opening':op}

def calibrate(artifact,cal):
 strength=artifact['likelihood_strength'];raw=[infer_raw(artifact,e,strength) for e in cal];heads={k:[] for k in ('vacant_now','vacant_action','vacant_joint','opening_within_30m')}
 for e,z in zip(cal,raw):
  n=e['now'];a=e['action'];w=np.full(n.shape,1./n.size)
  for k,key,y in (('vacant_now','pn',n==0),('vacant_action','pa',a==0),('vacant_joint','pj',(n==0)&(a==0))):heads[k].append((logit(z[key]),y,w))
  m=e['opening_valid'];l=logits_linear(artifact['opening_model'],e['context'].mean(1))[:,0];heads['opening_within_30m'].append((l[m],e['opening'][m],np.full(int(m.sum()),1./max(1,m.sum()))))
 artifact['calibration']={k:T.platt(v) for k,v in heads.items()};artifact['opening_deployment_enabled']=False;artifact['building_action_reference']='current public aggregate persistence, not a learned replacement';report={}
 for mode in ('conservative_min','direct_joint'):
  ff=[]
  for e,z in zip(cal,raw):q=predictions(artifact,e,z,mode,1.0000001);eligible=e['service'][:,None]&z['supported'][:,None]&e['event_supported'];ff.extend(q['score'][eligible&((e['now']>0)|(e['action']>0))].tolist())
  th=float(np.nextafter(max(ff),np.inf)) if ff else 0.;rows=[]
  for e,z in zip(cal,raw):
   case={**e,'supported':z['supported']};rows.append(T.metrics(artifact,case,predictions(artifact,e,z,mode,th)))
  true=sum(r['scopes']['native_service']['learned_joint']['true'] for r in rows);false=sum(r['scopes']['native_service']['learned_joint']['false'] for r in rows);count=sum(r['scopes']['native_service']['learned_joint']['true']>0 for r in rows);report[mode]={'threshold':th,'true_joint_vacancy_admissions':true,'false_joint_vacancy_admissions':false,'scenario_groups_nonzero_true':count,'positive_coverage_calibration_gate':bool(true>0 and false==0 and count>=2),'rows':rows}
 chosen=artifact['admission_score_mode'];artifact['admission_threshold']=report[chosen]['threshold'];artifact['calibration_admission_summary']={k:v for k,v in report[chosen].items() if k!='rows'};return artifact,report

def main():
 p=argparse.ArgumentParser(description=__doc__);p.add_argument('--manifest',type=Path,required=True);p.add_argument('--data-root',type=Path,required=True);p.add_argument('--out',type=Path,required=True);p.add_argument('--stage',choices=('fit','calibrate'),required=True);p.add_argument('--frozen-fit',type=Path);a=p.parse_args();a.out.mkdir(parents=True,exist_ok=False);fitplan,calplan=T.approved_plans(a.manifest)
 if a.stage=='fit':
  train=[]
  for x in fitplan:train.append(prep(a.data_root,x));print('prepared FIT event/context',x['id'],flush=True)
  inner=[e for e in train if e['plan']['id'] in T.INNER_IDS];sub=[e for e in train if e['plan']['id'] not in T.INNER_IDS];base=fit(sub);table=[];best=None
  for strength in STRENGTHS:
   rows=[]
   for e in inner:
    r=infer_raw(base,e,strength);rows.append({'id':e['plan']['id'],'metrics':rank_metrics(r,e)});print('inner',strength,e['plan']['id'],rows[-1]['metrics'],flush=True)
   table.append({'strength':strength,'groups':rows})
   for m in MODES:
    f=float(np.mean([x['metrics'][m]['false_fraction'] for x in rows]));ap=float(np.mean([x['metrics'][m]['joint_AP'] for x in rows]));k=(f,-ap,strength,m!='min')
    if best is None or k<best[0]:best=(k,strength,m)
  final=fit(train);artifact={**final,'format':V72_FILTER_FORMAT,'likelihood_strength':best[1],'admission_score_mode':'direct_joint' if best[2]=='joint' else 'conservative_min','FIT_internal_selection':{'criteria':'macro joint false fraction at 10% public nonempty matched budget, tie greater AP then simpler strength','table':table,'selected_strength':best[1],'selected_mode':best[2]},'manifest_sha256':T.sha(a.manifest),'training_reference_notebook_sha256':T.V71_SHA,'training_reference_scope':'initial V71/V68-equivalent FIT only','fit_input_hashes':{e['plan']['id']:e['source_hashes'] for e in train},'source_hashes':verify_sources(),'calibration_accessed':False,'acceptance_accessed':False}
  T.write(a.out/'fit_model_uncalibrated.json',artifact);print('filter fit checkpoint',T.sha(a.out/'fit_model_uncalibrated.json'),best[1:],flush=True);return
 assert a.frozen_fit is not None;model=T.read(a.frozen_fit);assert model['format']==V72_FILTER_FORMAT and model['source_hashes']==verify_sources() and model['manifest_sha256']==T.sha(a.manifest) and not model['calibration_accessed'] and not model['acceptance_accessed'];cal=[prep(a.data_root,x) for x in calplan];artifact,report=calibrate(model,cal);artifact['cal_input_hashes']={e['plan']['id']:e['source_hashes'] for e in cal};artifact['fit_checkpoint_sha256']=T.sha(a.frozen_fit);artifact['calibration_accessed']=True;T.write(a.out/'model.json',artifact);T.write(a.out/'calibration_metrics.json',report);print('filter calibrated model',T.sha(a.out/'model.json'),artifact['calibration_admission_summary'],flush=True)
if __name__=='__main__':main()
