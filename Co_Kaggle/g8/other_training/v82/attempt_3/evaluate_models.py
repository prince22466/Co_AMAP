"""Held-out target prediction diagnostics only; never fits or calibrates."""
import argparse,json,sys
from pathlib import Path
import numpy as np
from sklearn.metrics import average_precision_score,mean_absolute_error,brier_score_loss,log_loss
p=argparse.ArgumentParser();p.add_argument('--repo',required=True);p.add_argument('--data',required=True);p.add_argument('--models',required=True);p.add_argument('--out',required=True);a=p.parse_args()
root=Path(a.repo);sys.path.insert(0,str(root))
from Co_Kaggle.g8.rl.common.simulator import load_controller
C=load_controller(81,path=root/'Co_Kaggle/g8/submissions/submission-nb - Version 81.ipynb');G=C.get_action.__globals__
from _g8v81_adaptive_portable_hgb import FrozenHGB,FrozenIsotonic
m=np.load(a.models,allow_pickle=False);meta=json.loads(m['metadata'].tobytes());f=np.load(Path(a.data)/'features.npz',allow_pickle=False)
s=json.loads((Path(a.data)/'summary.json').read_text());assert s['target_only'] and s['case']=='building_train_8/singapore_7'
Y=f['labels'];T,R=Y.shape;H=f['heat_raw']
z=np.full((T,R),np.nan,float);z[1:]=np.clip((H[1:,:,33].astype(float)-H[:-1,:,44].astype(float))/np.maximum(.008,H[:-1,:,42].astype(float)),-12.,12.)
def rel(x):return x-np.nanmedian(x,axis=1,keepdims=True)
zz=np.full_like(z,np.nan);zz[1:]=z[:-1].astype(np.float32);oo=np.full_like(z,np.nan);oo[2:]=z[:-2].astype(np.float32);nf=np.stack([z,rel(z),z-zz,rel(z-zz),z-.5*(zz+oo),rel(z-.5*(zz+oo))],2).astype(np.float32)
def tensor(task,mode):
 if mode=='aug':return np.concatenate([f[task+'_raw'],f[task+'_norm'][:,:,-12:],nf],axis=2)
 return f[task+'_'+mode]
def heat_pred(clf,reg,iso,X):
 sh=X.shape;X=X.reshape(-1,sh[-1]);pr=np.clip(iso.predict(clf.predict_proba(X)[:,1]),.005,.995);mu=np.maximum(0.,reg.predict(X));mu=pr*np.clip(mu/np.maximum(pr,.05),1.,12.);return pr.reshape(sh[:2]),mu.reshape(sh[:2])
def heat_stats(pr,mu,mask):
 y=Y[mask];p=pr[mask];v=mu[mask];occ=y>0
 if len(y)==0 or not occ.any():return None
 return {'rows':y.size,'count_MAE':float(mean_absolute_error(y.ravel(),v.ravel())),'occupied_count_MAE':float(mean_absolute_error(y[occ],v[occ])),
 'occupancy_Brier':float(brier_score_loss(occ.ravel(),p.ravel())),'vacancy_AP':float(average_precision_score((~occ).ravel(),(1-p).ravel())),
 'occupancy_AP':float(average_precision_score(occ.ravel(),p.ravel())),
 'vacancy_precision_at_p_le_0_1':float(np.mean(~occ[p<=.1]))if (p<=.1).any() else None,'vacancy_admissions_at_p_le_0_1':int((p<=.1).sum())}
def pulse_stats(model,X):
 # Reward label is two ticks behind current gateway headcount; previous
 # transition is Y[t-3]-Y[t-4]. This heldout check cannot modify training.
 t=np.arange(4,T);t=t[f['pvalid'][t]]
 yr=np.clip(np.rint(Y[t-3]-Y[t-4]),-2,2).astype(int);p=model.predict_proba(X[t].reshape(-1,X.shape[-1])).reshape(len(t),R,5)
 nonzero=yr!=0
 return {'rows':yr.size,'event_AP':float(average_precision_score(nonzero.ravel(),(1-p[:,:,2]).ravel())),'arrival_AP':float(average_precision_score((yr>0).ravel(),p[:,:,3:].sum(2).ravel())),
 'departure_AP':float(average_precision_score((yr<0).ravel(),p[:,:,:2].sum(2).ravel())),
 'class_accuracy_on_event':float(np.mean(p[nonzero].argmax(1)-2==yr[nonzero]))}
result={'case':s['case'],'target_only':True,'steps':T,'pulse':{},'heat':{},'estimator':s}
h0=G['_v81_heat_model'];x=f['heat_raw'];valid=f['hvalid']
# Clock starts Sunday 06:00, each callback action leads into next five minutes.
slots=(72+np.arange(T)+1)%288;open1=(slots>=60)&(slots<=90);close=(slots>=192)&(slots<=228);core=(slots>90)&(slots<192)
result['pulse']['original']=pulse_stats(G['_v81_pulse_model'],f['pulse_raw'])
pr,mu=heat_pred(h0['clf'],h0['reg'],h0['iso'],x)
result['heat']['original']={k:heat_stats(pr,mu,v&valid)for k,v in {'all':np.ones(T,bool),'opening':open1,'closing':close,'core':core}.items()}
for mode in ('raw','norm','aug'):
 pn=mode+'_pulse';hn=mode+'_heat'
 if pn in meta:
    model=FrozenHGB(m,pn,meta[pn]);result['pulse'][mode]=pulse_stats(model,tensor('pulse',mode))
 if hn+'_clf' in meta:
    clf=FrozenHGB(m,hn+'_clf',meta[hn+'_clf']);reg=FrozenHGB(m,hn+'_reg',meta[hn+'_reg']);iso=FrozenIsotonic(m[hn+'_iso_x'],m[hn+'_iso_y'])
    pr,mu=heat_pred(clf,reg,iso,tensor('heat',mode));result['heat'][mode]={k:heat_stats(pr,mu,v&valid)for k,v in {'all':np.ones(T,bool),'opening':open1,'closing':close,'core':core}.items()}
# RLS convergence from only public sensor-response records, aggregated.
a0=f['rls'];result['estimator_days']={}
for d in range((T+287)//288):
 x=a0[d*288:min(T,(d+1)*288)]
 result['estimator_days'][str(d+1)]={'steps':len(x),'median_predictive_sigma_K':float(np.nanmedian(x[:,:,1])),'median_param_sigma_K':float(np.nanmedian(x[:,:,2])),
  'median_native_sigma_K':float(np.nanmedian(x[:,:,9])),'mean_trusted_room_share':float(np.mean(x[:,:,5])),'mean_updates_per_room_end':float(np.mean(x[-1,:,3])),'mean_active_coverage':float(np.mean(x[:,:,8]))}
Path(a.out).write_text(json.dumps(result,indent=2,allow_nan=False));print(json.dumps(result,indent=2),flush=True)
