"""Alternative occupant-count regression conditional on room occupancy.
Only the frozen non-target fit split and augmented public feature schema.
The classifier and calibrator are unchanged from the augmented model.
"""
from pathlib import Path
import argparse,json,hashlib,time,sys
import numpy as np
from sklearn.ensemble import HistGradientBoostingRegressor as HGR
from sklearn.metrics import mean_absolute_error
p=argparse.ArgumentParser();p.add_argument('--data',required=True);p.add_argument('--models',required=True);p.add_argument('--receipt',required=True);p.add_argument('--out',required=True);p.add_argument('--repo',required=True);p.add_argument('--deadline',type=float,required=True);a=p.parse_args()
assert time.time()<a.deadline-120
root=Path(a.repo);sys.path.insert(0,str(root))
from Co_Kaggle.g8.rl.common.simulator import load_controller
C=load_controller(81,path=root/'Co_Kaggle/g8/submissions/submission-nb - Version 81.ipynb');G=C.get_action.__globals__
from _g8v81_adaptive_portable_hgb import FrozenHGB,FrozenIsotonic
receipt=json.loads(Path(a.receipt).read_text());seed=receipt['seed']
assert receipt['status']=='complete'
arrays=dict(np.load(a.models,allow_pickle=False));meta=json.loads(arrays['metadata'].tobytes());srcsha=hashlib.sha256(Path(a.models).read_bytes()).hexdigest();assert srcsha==receipt['model_sha256']
def Xload(case):
 assert not case.startswith('building_train_8/')
 f=np.load(Path(a.data)/case.replace('/','_')/'features.npz',allow_pickle=False)
 H=f['heat_raw'];Y=f['labels'];T,R=Y.shape;ok=f['hvalid']
 z=np.full((T,R),np.nan,float);z[1:]=np.clip((H[1:,:,33].astype(float)-H[:-1,:,44].astype(float))/np.maximum(.008,H[:-1,:,42].astype(float)),-12.,12.)
 def rel(x):return x-np.nanmedian(x,axis=1,keepdims=True)
 zz=np.full_like(z,np.nan);zz[1:]=z[:-1].astype(np.float32);oo=np.full_like(z,np.nan);oo[2:]=z[:-2].astype(np.float32)
 nf=np.stack([z,rel(z),z-zz,rel(z-zz),z-.5*(zz+oo),rel(z-.5*(zz+oo))],2).astype(np.float32)
 X=np.concatenate([H,f['heat_norm'][:,:,-12:],nf],2)
 return X[ok].reshape(-1,X.shape[-1]),Y[ok].ravel()
Xs=[];ys=[];rng=np.random.default_rng(seed)
for c in receipt['split']['fit']:
 X,y=Xload(c);ix=np.flatnonzero(y>0)
 # Equal cap per building trajectory; all small samples retained.
 if len(ix)>40000:ix=rng.choice(ix,40000,replace=False)
 Xs.append(X[ix]);ys.append(y[ix])
X=np.concatenate(Xs);Y=np.concatenate(ys)
print('fitting conditional occupied count',len(Y),X.shape[-1],flush=True)
reg=HGR(loss='poisson',max_iter=160,max_leaf_nodes=31,min_samples_leaf=40,learning_rate=.065,l2_regularization=1.,early_stopping=False,random_state=seed)
reg.fit(X,Y)
name='cond_heat_reg';nodes=[p.nodes for row in reg._predictors for p in row];assert max(len(n)for n in nodes)<256
meta[name]={'features':int(reg.n_features_in_),'link':type(reg._loss.link).__name__,'classes':[]}
arrays[name+'_offset']=np.array([0,*np.cumsum([len(n)for n in nodes])],np.int32)
for k,f,t in [('feature','feature_idx',np.uint16),('threshold','num_threshold',np.float64),('left','left',np.uint8),('right','right',np.uint8),('leaf','is_leaf',np.uint8),('missing','missing_go_to_left',np.uint8),('value','value',np.float64)]:
 arrays[name+'_'+k]=np.concatenate([n[f]for n in nodes]).astype(t)
arrays[name+'_baseline']=reg._baseline_prediction.ravel().copy()
fr=FrozenHGB(arrays,name,meta[name]);assert np.array_equal(fr._raw(X[:512]),reg._raw_predict(X[:512]))
clf=FrozenHGB(arrays,'aug_heat_clf',meta['aug_heat_clf']);old=FrozenHGB(arrays,'aug_heat_reg',meta['aug_heat_reg'])
iso=FrozenIsotonic(arrays['aug_heat_iso_x'],arrays['aug_heat_iso_y'])
x=[];y=[]
for c in receipt['split']['holdout']:
 q,v=Xload(c);x.append(q);y.append(v)
x=np.concatenate(x);y=np.concatenate(y);pr=np.clip(iso.predict(clf.predict_proba(x)[:,1]),.005,.995)
oldmu=pr*np.clip(np.maximum(0.,old.predict(x))/np.maximum(.05,pr),1.,12.)
newmu=pr*np.clip(reg.predict(x),1.,12.)
o=y>0
result={'base_model_sha256':srcsha,'fit_rows':len(Y),'features':len(X[0]),'fit_cases':receipt['split']['fit'],'holdout_cases':receipt['split']['holdout'],'exact_numeric_parity':True,
 'unconditional_count_MAE':float(mean_absolute_error(y,oldmu)),'conditional_count_MAE':float(mean_absolute_error(y,newmu)),
 'unconditional_occupied_MAE':float(mean_absolute_error(y[o],oldmu[o])),'conditional_occupied_MAE':float(mean_absolute_error(y[o],newmu[o]))}
arrays['metadata']=np.frombuffer(json.dumps(meta,separators=(',',':')).encode(),np.uint8)
out=Path(a.out);out.mkdir(exist_ok=False,parents=True);np.savez_compressed(out/'models.npz',**arrays)
result['model_sha256']=hashlib.sha256((out/'models.npz').read_bytes()).hexdigest();(out/'receipt.json').write_text(json.dumps(result,indent=2));print(json.dumps(result,indent=2),flush=True)
