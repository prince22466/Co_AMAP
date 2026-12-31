"""Export only model parameters from the exact tested artifacts; no raw observations."""
import io,json,hashlib,time
from pathlib import Path
import joblib,numpy as np
from portable_hgb import load_frozen_models
r=Path(__file__).resolve().parent.parent;out=r/'v81_promotion';a={};m={}
pulse=joblib.load(r/'round3/pulse_event.joblib');heat=joblib.load(r/'heat_head/heat.joblib');prior=joblib.load(r/'opening_prior/model.joblib')
assert set(prior.keys())=={'model','scale','train','cal','holdout','scope'}
models={'pulse':pulse,'heat_clf':heat['clf'],'heat_reg':heat['reg'],'prior':prior['model']}
for name,model in models.items():
 assert model.is_categorical_ is None
 nodes=[p.nodes for row in model._predictors for p in row];assert max(len(n) for n in nodes)<256
 m[name]={'features':int(model.n_features_in_),'link':type(model._loss.link).__name__,'classes':getattr(model,'classes_',np.array([])).tolist()}
 a[name+'_offset']=np.array([0,*np.cumsum([len(n) for n in nodes])],np.int32)
 for k,f,t in [('feature','feature_idx',np.uint16),('threshold','num_threshold',np.float64),('left','left',np.uint8),('right','right',np.uint8),('leaf','is_leaf',np.uint8),('missing','missing_go_to_left',np.uint8),('value','value',np.float64)]:
  a[name+'_'+k]=np.concatenate([n[f] for n in nodes]).astype(t)
 a[name+'_baseline']=model._baseline_prediction.ravel().copy()
a['heat_idx']=np.asarray(heat['idx']);a['iso_x']=heat['iso'].X_thresholds_;a['iso_y']=heat['iso'].y_thresholds_
m.update(feature_names=heat['feature_names'],heat_names=list(heat['heat_names']),prior_scale=prior['scale'])
a['metadata']=np.frombuffer(json.dumps(m,separators=(',',':')).encode(),np.uint8)
np.savez_compressed(out/'frozen_models.npz',**a)
with np.load(out/'frozen_models.npz',allow_pickle=False) as z:p,h,pr=load_frozen_models(z,m)
rng=np.random.default_rng(42);report={}
for name,new,old in [('pulse',p,pulse),('heat_clf',h['clf'],heat['clf']),('heat_reg',h['reg'],heat['reg']),('prior',pr['model'],prior['model'])]:
 x=rng.normal(size=(512,old.n_features_in_));x[:64]*=100;x[rng.random(x.shape)<.12]=np.nan
 # Include exact learned split thresholds and their adjacent float64 values.
 for i in range(128):
  n=old._predictors[i%len(old._predictors)][0].nodes;idx=np.flatnonzero(~n['is_leaf'].astype(bool))[0];f=n['feature_idx'][idx];t=n['num_threshold'][idx];x[i,f]=[t,np.nextafter(t,-np.inf),np.nextafter(t,np.inf)][i%3]
 target=old._raw_predict(x);nat=new._raw(x);fallback=new._raw(x,False)
 assert np.array_equal(nat,target),(name,np.max(np.abs(nat-target)));assert np.array_equal(fallback,target),(name,np.max(np.abs(fallback-target)))
 fn='predict_proba' if hasattr(old,'predict_proba') else 'predict';v=getattr(new,fn)(x);ref=getattr(old,fn)(x);np.testing.assert_allclose(v,ref,rtol=0,atol=2e-15)
 report[name]={'rows':len(x),'raw_exact_native':True,'raw_exact_numpy':True,'max_prediction_error':float(np.max(np.abs(v-ref))),'native_accelerator':new._native is not None}
iso=heat['iso'];pts=np.r_[np.linspace(0,1,1000),iso.X_thresholds_];np.testing.assert_allclose(h['iso'].predict(pts),iso.predict(pts),rtol=0,atol=2e-15)
report['isotonic_max_error']=float(np.max(abs(h['iso'].predict(pts)-iso.predict(pts))))
report['model_sha256']=hashlib.sha256((out/'frozen_models.npz').read_bytes()).hexdigest()
report['original_sha256']={x:hashlib.sha256((r/x).read_bytes()).hexdigest() for x in ['round3/pulse_event.joblib','heat_head/heat.joblib','opening_prior/model.joblib']}
(out/'model_parity.json').write_text(json.dumps(report,indent=2)+'\n');print(json.dumps(report,indent=2));print('numeric bytes',(out/'frozen_models.npz').stat().st_size)
