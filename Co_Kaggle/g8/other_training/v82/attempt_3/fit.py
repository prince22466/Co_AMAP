"""Train matched raw/normalized GBDTs on non-target building layouts only.
Calibration uses all building_train_5 cases; independent diagnostic
holdout is building_train_7. Building_train_8 is never fit or calibrated.
Outputs compact numeric arrays (no raw observations or labels).
"""
import argparse,json,os,sys,hashlib,time
from pathlib import Path
import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier as HGC,HistGradientBoostingRegressor as HGR
from sklearn.isotonic import IsotonicRegression
from sklearn.metrics import average_precision_score,log_loss,mean_absolute_error,brier_score_loss
from sklearn.utils.class_weight import compute_sample_weight
p=argparse.ArgumentParser();p.add_argument('--data',required=True);p.add_argument('--out',required=True);p.add_argument('--repo');p.add_argument('--seed',type=int,default=184271);p.add_argument('--deadline',type=float,required=True);p.add_argument('--heat-rows',type=int,default=220000);p.add_argument('--pulse-rounds',type=int,default=120);p.add_argument('--heat-rounds',type=int,default=140);p.add_argument('--augment',action='store_true');a=p.parse_args()
assert time.time()<a.deadline
root=Path(a.repo).resolve() if a.repo else Path(__file__).parent.parent/'repo'
sys.path.insert(0,str(root))
from Co_Kaggle.g8.rl.common.simulator import load_controller
C=load_controller(81,path=root/'Co_Kaggle/g8/submissions/submission-nb - Version 81.ipynb');G=C.get_action.__globals__
from _g8v81_adaptive_portable_hgb import FrozenHGB
orig_pulse=G['_v81_pulse_model'];orig_heat=G['_v81_heat_model']
heat_feature_names=[orig_heat['feature_names'][int(i)]for i in orig_heat['idx']]+list(orig_heat['heat_names'])
assert tuple(heat_feature_names[i] for i in (33,44,42))==('measured_minus_high','current_minus_high','sigma')
rng=np.random.default_rng(a.seed);out=Path(a.out);out.mkdir(parents=True,exist_ok=False)
paths={'fit':[],'cal':[],'holdout':[]};summaries={};align=[]
for d in sorted(Path(a.data).glob('building_train_*')):
 if not (d/'summary.json').is_file():continue
 try:s=json.loads((d/'summary.json').read_text())
 except json.JSONDecodeError:continue
 assert not s.get('target_only') and not s['case'].startswith('building_train_8/'),s['case']
 if s['status']!='complete':continue
 layout=int(s['case'].split('/')[0].split('_')[-1])
 kind='fit' if layout in (1,2,4) else ('cal' if layout==5 else 'holdout')
 assert layout in (1,2,4,5,7)
 paths[kind].append(d);summaries[s['case']]=s
 assert s['schema_sha']==next(iter(summaries.values()))['schema_sha']
 al=s['headcount_alignment_MAE_lags_0_1_2_3']
 if all(x is not None for x in al):align.append(al)
assert all(paths.values()) and len(paths['fit'])>=6
al=np.mean(align,axis=0);lag=int(np.argmin(al));assert lag in (0,1,2)
assert al[lag]<.25 and sorted(al)[1]>al[lag]+.05,(al,lag)
print('split',{k:[str(x.name)for x in v]for k,v in paths.items()},'aggregate lag MAE',al.tolist(),'selected',lag,flush=True)
# Building headcount at t matches evaluator label at t-lag. The pulse
# predicts the previous observed aggregate transition, from t-2 to t-1.
def load_rows(split,task,mode):
    Xs=[];ys=[];groups=[]
    for d in paths[split]:
        with np.load(d/'features.npz',allow_pickle=False) as f:
            Y=f['labels'];valid=f['pvalid' if task=='pulse' else 'hvalid']
            if mode=='aug':
                X=f[task+'_raw'];H=f['heat_raw'];R=X.shape[1];T=len(Y)
                # Same prequential residual reconstructed from stored public
                # float32 features: measured/current relative to a constant
                # comfort ceiling, and the previous (pre-update) sigma.
                z=np.full((T,R),np.nan,float)
                z[1:]=np.clip((H[1:,:,33].astype(float)-H[:-1,:,44].astype(float))/np.maximum(.008,H[:-1,:,42].astype(float)),-12.,12.)
                def rel(x):
                    ok=np.isfinite(x);return x-np.nanmedian(x,axis=1,keepdims=True)
                zz=np.full_like(z,np.nan);zz[1:]=z[:-1].astype(np.float32);oo=np.full_like(z,np.nan);oo[2:]=z[:-2].astype(np.float32)
                nf=np.stack([z,rel(z),z-zz,rel(z-zz),z-.5*(zz+oo),rel(z-.5*(zz+oo))],2).astype(np.float32)
                X=np.concatenate([X,f[task+'_norm'][:,:,-12:],nf],axis=2)
            else:X=f[task+'_'+mode]
            R=X.shape[1];T=len(Y)
            if task=='pulse':
                t=np.arange(lag+2,T);y=np.clip(np.rint(Y[t-lag-1]-Y[t-lag-2]),-2,2).astype(int)
                valid=valid[t];X=X[t]
            else:t=np.arange(T);y=Y.copy()
            X=X[valid].reshape(-1,X.shape[-1]);y=y[valid].reshape(-1)
            Xs.append(X.astype(np.float32,copy=False));ys.append(y)
            groups.extend([d.name]*len(y))
    return np.concatenate(Xs),np.concatenate(ys),np.asarray(groups)
def same_labels(task,split):
    xr,y,groups=load_rows(split,task,'raw');xn,yn,gn=load_rows(split,task,'norm')
    assert np.array_equal(y,yn) and np.array_equal(groups,gn)
    return xr,xn,y,groups
arrays={};meta={};parity={}
def export(name,model,probe):
    nodes=[p.nodes for row in model._predictors for p in row];assert max(len(n)for n in nodes)<256
    meta[name]={'features':int(model.n_features_in_),'link':type(model._loss.link).__name__,'classes':getattr(model,'classes_',np.array([])).tolist()}
    arrays[name+'_offset']=np.array([0,*np.cumsum([len(n)for n in nodes])],np.int32)
    for k,f,t in [('feature','feature_idx',np.uint16),('threshold','num_threshold',np.float64),('left','left',np.uint8),('right','right',np.uint8),('leaf','is_leaf',np.uint8),('missing','missing_go_to_left',np.uint8),('value','value',np.float64)]:
        arrays[name+'_'+k]=np.concatenate([n[f]for n in nodes]).astype(t)
    arrays[name+'_baseline']=model._baseline_prediction.ravel().copy()
    fr=FrozenHGB(arrays,name,meta[name]);z=np.asarray(probe[:512],np.float64)
    assert np.array_equal(fr._raw(z),model._raw_predict(z)),name
    fn='predict_proba' if hasattr(model,'predict_proba') else 'predict';v=getattr(fr,fn)(z);ref=getattr(model,fn)(z)
    np.testing.assert_allclose(v,ref,rtol=0,atol=2e-15)
    parity[name]={'rows':len(z),'raw_exact':True,'max_prediction_error':float(np.max(np.abs(v-ref)))}
def pulse_metrics(model,x,y):
    p=model.predict_proba(x);cls=np.asarray(model.classes_,int);assert np.array_equal(cls,np.arange(-2,3))
    nonzero=y!=0;pp=1-p[:,2];ans={'event_AP':float(average_precision_score(nonzero,pp)),'signed_event_macro_AP':float(np.mean([average_precision_score(y==k,p[:,k+2])for k in [-2,-1,1,2] if np.any(y==k)])),
     'sign_AP':float(np.mean([average_precision_score(y<0,p[:,:2].sum(1)),average_precision_score(y>0,p[:,3:].sum(1))])),
     'event_accuracy':float(np.mean(cls[p[nonzero].argmax(1)]==y[nonzero])),'multiclass_logloss':float(log_loss(y,p,labels=cls))}
    return ans
def heat_pred(clf,reg,iso,x):
    pr=np.clip(iso.predict(clf.predict_proba(x)[:,1]),.005,.995)
    mu=np.maximum(0.,reg.predict(x));mu=pr*np.clip(mu/np.maximum(pr,.05),1.,12.)
    return pr,mu
def heat_metrics(pr,mu,y):
    occ=y>0;return {'count_MAE':float(mean_absolute_error(y,mu)),
       'occupied_count_MAE':float(mean_absolute_error(y[occ],mu[occ])),'vacancy_AP':float(average_precision_score(~occ,1-pr)),
       'occupancy_Brier':float(brier_score_loss(occ,pr)),'occupancy_AP':float(average_precision_score(occ,pr))}
report={'seed':a.seed,'split':{k:[summaries[json.loads((d/'summary.json').read_text())['case']]['case']for d in v]for k,v in paths.items()},
        'label_lag':lag,'headcount_alignment_MAE_0_to_3':al.tolist(),'fit':{},'heldout':{},'parity':parity}
def save():
    arrays['metadata']=np.frombuffer(json.dumps(meta,separators=(',',':')).encode(),np.uint8)
    np.savez_compressed(out/'models.tmp.npz',**arrays)
    (out/'models.tmp.npz').replace(out/'models.npz')
    report['model_sha256']=hashlib.sha256((out/'models.npz').read_bytes()).hexdigest()
    (out/'training_receipt.json').write_text(json.dumps(report,indent=2,allow_nan=False))
# pulse sample: all signed events and a reproducibly sampled no-event
# subset; balanced class weights match the likelihood interpretation.
xr,xn,y,groups=same_labels('pulse','fit');ix0=np.flatnonzero(y==0);ix1=np.flatnonzero(y!=0)
ix=np.r_[ix1,rng.choice(ix0,min(len(ix0),8*len(ix1)),replace=False)];rng.shuffle(ix)
w=compute_sample_weight('balanced',y[ix]);Xh0,Xh1,yh,gh=same_labels('pulse','holdout')
report['fit']['pulse']={'n_total':len(y),'n_fit':len(ix),'events':int((y[ix]!=0).sum()),'class_counts':{str(k):int((y[ix]==k).sum())for k in range(-2,3)}}
report['heldout']['original_pulse']=pulse_metrics(orig_pulse,Xh0,yh)
pulse_arms=[('raw_pulse',xr,Xh0),('norm_pulse',xn,Xh1)]
if a.augment:
    xa,ya,_=load_rows('fit','pulse','aug');xha,yha,_=load_rows('holdout','pulse','aug');assert np.array_equal(ya,y) and np.array_equal(yha,yh)
    pulse_arms.append(('aug_pulse',xa,xha))
for name,X,Xh in pulse_arms:
    assert time.time()<a.deadline-180
    t=time.monotonic();print('fit',name,len(ix),X.shape[-1],flush=True)
    model=HGC(max_iter=a.pulse_rounds,max_leaf_nodes=31,min_samples_leaf=30,learning_rate=.07,l2_regularization=1.,early_stopping=False,random_state=a.seed)
    model.fit(X[ix],y[ix],sample_weight=w)
    report['heldout'][name]=pulse_metrics(model,Xh,yh);export(name,model,Xh)
    report['fit'][name]={'seconds':time.monotonic()-t,'features':X.shape[-1],'rounds':a.pulse_rounds};print(name,report['heldout'][name],flush=True);save()
del xr,xn,groups,Xh0,Xh1,X,Xh,model,pulse_arms
if a.augment:del xa,xha,ya,yha
# heat sample identical across raw and normalized variants. Stratify by
# case so a single large floor plan cannot dominate the sample.
xr,xn,y,groups=same_labels('heat','fit');xcal0,xcal1,ycal,gcal=same_labels('heat','cal');xh0,xh1,yh,gh=same_labels('heat','holdout')
ix=[]
for k in np.unique(groups):
    v=np.flatnonzero(groups==k);n=min(len(v),max(1,a.heat_rows//len(np.unique(groups))))
    ix.extend(rng.choice(v,n,replace=False))
ix=np.asarray(ix);rng.shuffle(ix)
report['fit']['heat']={'n_total':len(y),'n_fit':len(ix),'calibration_rows':len(ycal),'heldout_rows':len(yh)}
pr,mu=heat_pred(orig_heat['clf'],orig_heat['reg'],orig_heat['iso'],xh0);report['heldout']['original_heat']=heat_metrics(pr,mu,yh)
heat_arms=[('raw_heat',xr,xcal0,xh0),('norm_heat',xn,xcal1,xh1)]
if a.augment:
    xa,ya,_=load_rows('fit','heat','aug');xca,yca,_=load_rows('cal','heat','aug');xha,yha,_=load_rows('holdout','heat','aug');assert np.array_equal(ya,y) and np.array_equal(yca,ycal) and np.array_equal(yha,yh)
    heat_arms.append(('aug_heat',xa,xca,xha))
for name,X,Xcal,Xh in heat_arms:
    assert time.time()<a.deadline-180
    t=time.monotonic();print('fit',name,len(ix),X.shape[-1],flush=True)
    clf=HGC(max_iter=a.heat_rounds,max_leaf_nodes=47,min_samples_leaf=50,learning_rate=.075,l2_regularization=1.,early_stopping=False,random_state=a.seed)
    reg=HGR(loss='poisson',max_iter=a.heat_rounds,max_leaf_nodes=47,min_samples_leaf=50,learning_rate=.075,l2_regularization=1.,early_stopping=False,random_state=a.seed)
    clf.fit(X[ix],y[ix]>0);reg.fit(X[ix],y[ix])
    iso=IsotonicRegression(out_of_bounds='clip',y_min=.005,y_max=.995).fit(clf.predict_proba(Xcal)[:,1],ycal>0)
    arrays[name+'_iso_x']=iso.X_thresholds_;arrays[name+'_iso_y']=iso.y_thresholds_;meta[name]={'calibration_layout':5}
    pr,mu=heat_pred(clf,reg,iso,Xh);report['heldout'][name]=heat_metrics(pr,mu,yh)
    export(name+'_clf',clf,Xh);export(name+'_reg',reg,Xh)
    report['fit'][name]={'seconds':time.monotonic()-t,'features':X.shape[-1],'rounds':a.heat_rounds};print(name,report['heldout'][name],flush=True);save()
report['status']='complete';save();print(json.dumps(report,indent=2),flush=True)
