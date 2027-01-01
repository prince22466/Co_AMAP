"""Diagnostic-only conditional-count model comparison on a held-out trace."""
import sys,json,numpy as np
from pathlib import Path
repo,data,models,out=map(Path,sys.argv[1:]);sys.path.insert(0,str(repo.resolve()))
from Co_Kaggle.g8.rl.common.simulator import load_controller
C=load_controller(81,path=repo/'Co_Kaggle/g8/submissions/submission-nb - Version 81.ipynb')
from _g8v81_adaptive_portable_hgb import FrozenHGB,FrozenIsotonic
s=json.loads((data/'summary.json').read_text());assert s['target_only']
f=np.load(data/'features.npz',allow_pickle=False);H=f['heat_raw'];Y=f['labels'];T,R=Y.shape;ok=f['hvalid']
z=np.full((T,R),np.nan);z[1:]=np.clip((H[1:,:,33].astype(float)-H[:-1,:,44].astype(float))/np.maximum(.008,H[:-1,:,42].astype(float)),-12,12)
def rel(x):return x-np.nanmedian(x,axis=1,keepdims=True)
zz=np.full_like(z,np.nan);zz[1:]=z[:-1].astype(np.float32);oo=np.full_like(z,np.nan);oo[2:]=z[:-2].astype(np.float32);nf=np.stack([z,rel(z),z-zz,rel(z-zz),z-.5*(zz+oo),rel(z-.5*(zz+oo))],2).astype(np.float32)
X=np.concatenate([H,f['heat_norm'][:,:,-12:],nf],2)[ok].reshape(-1,167);y=Y[ok].ravel()
m=np.load(models,allow_pickle=False);meta=json.loads(m['metadata'].tobytes());clf=FrozenHGB(m,'aug_heat_clf',meta['aug_heat_clf']);old=FrozenHGB(m,'aug_heat_reg',meta['aug_heat_reg']);new=FrozenHGB(m,'cond_heat_reg',meta['cond_heat_reg']);iso=FrozenIsotonic(m['aug_heat_iso_x'],m['aug_heat_iso_y']);p=np.clip(iso.predict(clf.predict_proba(X)[:,1]),.005,.995)
a=p*np.clip(old.predict(X)/np.maximum(p,.05),1,12);b=p*np.clip(new.predict(X),1,12);o=y>0
q={'target_only':True,'steps':T,'baseline_aug_count_MAE':float(np.abs(a-y).mean()),'conditional_count_MAE':float(np.abs(b-y).mean()),'baseline_aug_occupied_MAE':float(np.abs(a[o]-y[o]).mean()),'conditional_occupied_MAE':float(np.abs(b[o]-y[o]).mean())}
out.write_text(json.dumps(q,indent=2));print(json.dumps(q))
