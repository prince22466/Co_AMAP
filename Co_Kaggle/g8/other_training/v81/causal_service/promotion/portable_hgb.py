"""Portable numeric inference for these frozen, noncategorical HGB models.
No pickle, network, evaluator, training data or external model files. A
compatible sklearn TreePredictor accelerates the same numeric traversal;
otherwise the NumPy traversal preserves the tree/iteration summation order.
"""
import numpy as np
from scipy.special import expit

class FrozenHGB:
    def __init__(self, arrays, prefix, info):
        self.arrays={k: arrays[prefix+'_'+k] for k in ('offset','feature','threshold','left','right','leaf','missing','value','baseline')}
        self.n_features_in_=int(info['features']); self.link=info['link']; self.classes_=np.asarray(info.get('classes',[]));self.n_outputs=len(self.arrays['baseline']);self._native=None
        # Optional acceleration only. Numeric model format is independent of sklearn.
        try:
            from sklearn.ensemble._hist_gradient_boosting.predictor import TreePredictor
            from sklearn.ensemble._hist_gradient_boosting.common import PREDICTOR_RECORD_DTYPE
            a=self.arrays; trees=[]
            for i,j in zip(a['offset'][:-1],a['offset'][1:]):
                nd=np.zeros(int(j-i),dtype=PREDICTOR_RECORD_DTYPE)
                for name,k in [('feature_idx','feature'),('num_threshold','threshold'),('left','left'),('right','right'),('is_leaf','leaf'),('missing_go_to_left','missing'),('value','value')]:nd[name]=a[k][i:j]
                empty=np.zeros((0,8),np.uint32);trees.append(TreePredictor(nd,empty,empty))
            self._native=trees
            probe=np.zeros((3,self.n_features_in_),np.float64);probe[1,:]=np.nan;probe[2,:]=1.
            if not np.array_equal(self._raw(probe,True),self._raw(probe,False)):self._native=None
        except (ImportError,AttributeError,TypeError,ValueError,RuntimeError,IndexError):self._native=None
    def _raw(self,X,native=True):
        X=np.asarray(X,dtype=np.float64,order='C'); a=self.arrays
        if X.ndim!=2 or X.shape[1]!=self.n_features_in_:raise ValueError('HGB feature shape')
        raw=np.broadcast_to(a['baseline'],(len(X),self.n_outputs)).copy()
        if native and self._native is not None:
            empty=np.zeros((0,8),np.uint32); fmap=np.zeros(self.n_features_in_,np.uint32)
            try:
                for i,t in enumerate(self._native):raw[:,i%self.n_outputs]+=t.predict(X,empty,fmap,1)
                return raw
            except (TypeError,ValueError,RuntimeError,AttributeError,IndexError):self._native=None;return self._raw(X,False)
        roots=a['offset'][:-1];row=np.arange(len(X))[:,None];nodes=np.broadcast_to(roots,(len(X),len(roots))).copy()
        while True:
            active=~a['leaf'][nodes].astype(bool)
            if not active.any():break
            v=X[row,a['feature'][nodes]];left=np.where(np.isnan(v),a['missing'][nodes].astype(bool),v<=a['threshold'][nodes]);child=np.where(left,a['left'][nodes],a['right'][nodes]);nodes=np.where(active,roots+child,nodes)
        vals=a['value'][nodes].reshape(len(X),-1,self.n_outputs)
        # add.accumulate includes baseline, preserving original sequential addition.
        return np.add.accumulate(np.concatenate((raw[:,None,:],vals),axis=1),axis=1)[:,-1,:]
    def predict_proba(self,X):
        z=self._raw(X)
        if self.link=='LogitLink':
            p=expit(z[:,0]);return np.column_stack((1-p,p))
        if self.link!='MultinomialLogit':raise ValueError('not a classifier')
        z-=z.max(axis=1,keepdims=True);np.exp(z,out=z);z/=z.sum(axis=1,keepdims=True);return z
    def predict(self,X):
        z=self._raw(X)[:,0]
        if self.link=='LogLink':return np.exp(z)
        if self.link=='IdentityLink':return z
        return self.classes_[np.argmax(self.predict_proba(X),axis=1)]

class FrozenIsotonic:
    def __init__(self,x,y):self.x=x;self.y=y
    def predict(self,v):return np.interp(v,self.x,self.y)


def load_frozen_models(arrays,metadata):
    pulse=FrozenHGB(arrays,'pulse',metadata['pulse']);clf=FrozenHGB(arrays,'heat_clf',metadata['heat_clf']);reg=FrozenHGB(arrays,'heat_reg',metadata['heat_reg']);prior=FrozenHGB(arrays,'prior',metadata['prior'])
    heat={'clf':clf,'reg':reg,'iso':FrozenIsotonic(arrays['iso_x'],arrays['iso_y']),'idx':arrays['heat_idx'],'feature_names':metadata['feature_names'],'heat_names':metadata['heat_names']}
    return pulse,heat,{'model':prior,'scale':metadata['prior_scale']}
