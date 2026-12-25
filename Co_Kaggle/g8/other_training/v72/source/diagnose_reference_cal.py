"""Frozen initial V72 score discrimination analysis on approved CAL cache only.
No retraining, threshold edits, or independent acceptance data access.
"""
import argparse,json,math
from pathlib import Path
import numpy as np
from sklearn.metrics import average_precision_score,roc_auc_score
import train_occupancy_v72 as T
REF='d142f523a3d0d083a1399533acc426abb56fe670a12578318b43bebf993e76e9'
SEED=731221

def rank(score,mask,budget):
 c=np.zeros(mask.shape,bool);n=int(mask.sum());
 if budget<=0 or budget>n:return c, False
 z=score[mask];ix=np.lexsort((np.random.default_rng(SEED).random(len(z)),-z));keep=np.zeros(len(z),bool);keep[ix[:budget]]=True;c[mask]=keep;return c,True

def diag(s,y,mask):
 z=s[mask];t=y[mask];a=z[t];b=z[~t];return {'n':len(z),'positive':len(a),'negative':len(b),'AP':float(average_precision_score(t,z)) if len(a) and len(b) else None,'ROC_AUC':float(roc_auc_score(t,z)) if len(a) and len(b) else None,'true_q05_50_95_max':np.quantile(a,[.05,.5,.95,1]).tolist() if len(a) else None,'false_q05_50_95_max':np.quantile(b,[.05,.5,.95,1]).tolist() if len(b) else None}
def main():
 p=argparse.ArgumentParser(description=__doc__);p.add_argument('--manifest',type=Path,required=True);p.add_argument('--cache',type=Path,required=True);p.add_argument('--model',type=Path,required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args();assert not a.out.exists() and T.sha(a.model)==REF;m=T.read(a.model);_,plans=T.approved_plans(a.manifest);cases=[];arrs=[]
 for plan in plans:
  e=T.load_cache(a.cache/plan['id']);assert e['plan']==plan and e['receipt']['input_hashes']==m['cal_manifests'][plan['id']];r=T.calibrated_predictions(m,e);scope=np.broadcast_to(e['service'][:,None]&e['supported'][:,None],e['now'].shape);truth=(e['now']==0)&(e['action']==0);joint_y=np.where(truth,0.,1.);n=scope.sum();bottleneck=np.argmin(np.stack([r['now'],r['action'],r['joint'],r['dm']],axis=-1),axis=-1);names=('direct_now','direct_action','direct_joint','DM_coherent_now')
  # Untrained cap-free uniform allocation is a nonlocalizing aggregate/context baseline.
  uniform=np.broadcast_to(np.power(1.-1./e['now'].shape[1],e['total'])[:,None],scope.shape)
  score={'frozen_min_score':r['score'],'direct_joint_probability_diagnostic':r['joint'],'direct_now_probability':r['now'],'direct_action_probability':r['action'],'DM_coherent_now_probability':r['dm'],'uniform_no_room_context':uniform}
  entry={'id':plan['id'],'n_service':int(n),'native_calls':int((scope&e['native']).sum()),'available_true':int((scope&truth).sum()),'bottleneck_counts_true':{k:int((scope&truth&(bottleneck==i)).sum()) for i,k in enumerate(names)},'score_discrimination':{k:diag(s,truth,scope) for k,s in score.items()},'matched_retrospective':{}}
  for k,s in score.items():
   entry['matched_retrospective'][k]={}
   for label,budget in [('native',int((scope&e['native']).sum())),('5pct_service',int(np.floor(.05*n))),('10pct_service',int(np.floor(.10*n))),('25pct_service',int(np.floor(.25*n)))]:
    call,ok=rank(s,scope,budget);entry['matched_retrospective'][k][label]={'budget':budget,'available':ok,'joint':T.binary_metrics(call,joint_y,scope),'action':T.binary_metrics(call,e['action'],scope),'native_context_not_used_for_ranking':True}
  cases.append(entry);arrs.append((e,r,scope,truth))
 # Not a new calibrated artifact: diagnostic best empirical zero joint false
 # on these same cal data for comparing restrictive min vs direct joint score.
 out={'scope':'Initial reference CAL discrimination and matched coverage diagnostic only; immutable checkpoint/threshold unchanged. Never use as an independent promotion or retune threshold on acceptance.','model_sha256':REF,'cases':cases,'retrospective_zero_false_envelope_diagnostic':{}}
 for k in ('score','joint'):
  z=[]
  for e,r,s,y in arrs:z.extend(r[k][s&~y].tolist())
  th=float(np.nextafter(max(z),np.inf)) if z else 0.;rr=[]
  for e,r,s,y in arrs:
   c=np.stack([T.v72_admission(row,N,th,ok) for row,N,ok in zip(r[k],e['total'],e['supported'])]);rr.append({'id':e['plan']['id'],'joint':T.binary_metrics(c,np.where(y,0.,1.),s),'action':T.binary_metrics(c,e['action'],s)})
  out['retrospective_zero_false_envelope_diagnostic'][k]={'threshold_diagnostic_not_deployment':th,'groups':rr}
 T.write(a.out,out);print('diagnosis sha',T.sha(a.out))
if __name__=='__main__':main()
