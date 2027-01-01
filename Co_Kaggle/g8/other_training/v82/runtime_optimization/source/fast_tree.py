"""Optional no-fast-math JIT for frozen HGB inference. No new model or
numeric approximation; native/portable original path remains fallback."""
import numpy as np
import math
try:
    from numba import njit as _v82_njit
except Exception:
    _v82_njit=None

def _v82_tree_kernel(X,roots,features,thresholds,left,right,leaf,missing,values,baseline):
    nout=len(baseline)
    result=np.empty((len(X),nout),np.float64)
    for r in range(len(X)):
        for j in range(nout):result[r,j]=baseline[j]
        for i in range(len(roots)):
            root=roots[i];node=root
            while not leaf[node]:
                value=X[r,features[node]]
                go_left=missing[node]!=0 if math.isnan(value) else value<=thresholds[node]
                node=root+(left[node] if go_left else right[node])
            result[r,i%nout]+=values[node]
    return result

if _v82_njit is not None:
    try:_v82_tree_jit=_v82_njit(cache=False,fastmath=False,nogil=True)(_v82_tree_kernel)
    except Exception:_v82_tree_jit=None
else:_v82_tree_jit=None

from _g8v81_adaptive_portable_hgb import FrozenHGB as _v82_hgb
_v82_tree_native=_v82_hgb._raw

def _v82_tree_raw(self,X,native=True):
    if not native or _v82_tree_jit is None or getattr(self,'_v82_jit_ok',None) is False:
        return _v82_tree_native(self,X,native)
    a=self.arrays;X=np.asarray(X,dtype=np.float64,order='C')
    if X.ndim!=2 or X.shape[1]!=self.n_features_in_:raise ValueError('HGB feature shape')
    try:
        args=(a['offset'][:-1],a['feature'],a['threshold'],a['left'],a['right'],a['leaf'],a['missing'],a['value'],a['baseline'])
        if getattr(self,'_v82_jit_ok',None) is None:
            # One-time per frozen model; cover NaNs, split ties, consecutive
            # summation, and a real feature batch. Fall back on mismatch.
            probe=np.zeros((3,self.n_features_in_),np.float64);probe[1,:]=np.nan;probe[2,:]=1.
            probe=np.concatenate((probe,X),axis=0)
            got=_v82_tree_jit(probe,*args);expected=_v82_tree_native(self,probe)
            self._v82_jit_ok=bool(np.array_equal(got,expected))
            if not self._v82_jit_ok:return expected[3:].copy()
            return got[3:].copy()
        return _v82_tree_jit(X,*args)
    except Exception:
        self._v82_jit_ok=False
        return _v82_tree_native(self,X,native)
_v82_hgb._raw=_v82_tree_raw
