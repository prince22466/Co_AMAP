"""NumPy-only frozen inference; no sklearn, simulator, or evaluator labels."""
from pathlib import Path
import json
import numpy as np
def encode(X,idx,mean,std):
    z=X[:,idx];missing=~np.isfinite(z)
    z=np.clip((np.where(missing,mean,z)-mean)/std,-10.,10.)
    return np.concatenate([z,missing.astype(np.float32)],axis=1).astype(np.float32)
def survival(p):return np.cumsum(p[:,::-1],axis=1)[:,::-1][:,1:]
class PortableReturnHead:
    def __init__(self,dir):
        self.dir=Path(dir);self.manifest=json.loads((self.dir/'frozen_manifest.json').read_text())
        name=self.manifest['winner']
        self.parts=('mlp_full','trees_full') if name=='ensemble' else (name,)
        self.models={}
        for p in self.parts:
            with np.load(self.dir/(p+'.npz'),allow_pickle=False) as z:self.models[p]={k:z[k] for k in z.files}
        with np.load(self.dir/'calibration.npz',allow_pickle=False) as z:self.knots=[(z[f'x{j}'],z[f'y{j}']) for j in range(10)]
    def _predict(self,name,F):
        m=self.models[name];z=encode(F,m['idx'],m['mean'],m['std'])
        if name.startswith('trees'):
            rows=np.arange(len(z))[:,None];nodes=np.broadcast_to(m['roots'][None,:],(len(z),len(m['roots']))).copy()
            for _ in range(int(m['max_depth'])+1):
                feat=m['feature'][nodes];active=feat>=0
                if not active.any():break
                selected=z[rows,np.maximum(feat,0)]<=m['threshold'][nodes]
                nodes=np.where(active,np.where(selected,m['left'][nodes],m['right'][nodes]),nodes)
            assert np.all(m['feature'][nodes]<0)
            p=m['values'][nodes].mean(axis=1)
            return survival(p).astype(np.float32)
        n=sum(k.startswith('param') for k in m);hazard=m[f'param{n-1}'].shape[0]==10
        for i in range(0,n,2):
            z=z@m[f'param{i}']+m[f'param{i+1}']
            if i<n-2:z=np.maximum(z,0)
        if hazard:
            q=1/(1+np.exp(-np.clip(z,-25.,25.)))
            return np.cumprod(1-q,axis=1)
        z=z-z.max(axis=1,keepdims=True);p=np.exp(z);p/=p.sum(1,keepdims=True)
        return survival(p)
    def predict(self,F):
        assert F.ndim==2 and F.shape[1]==len(self.manifest['feature_names'])
        s=np.mean([self._predict(p,F) for p in self.parts],axis=0)
        c=np.stack([np.interp(s[:,j],x,y) for j,(x,y) in enumerate(self.knots)],1)
        return s,np.minimum.accumulate(c,axis=1).astype(np.float32)
