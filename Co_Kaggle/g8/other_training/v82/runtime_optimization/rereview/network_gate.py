"""Experimental optional network solver with optimality certificate and
work bound. Fall back to the original LP on any unsupported result."""
from types import SimpleNamespace as _v82_result
def _v82_try_network(self,cost,A,bal,bounds,u,v,upper,nodes):
    global network_ssap
    if network_ssap is None or self.n<45 or len(self.N)<12 or len(u)*int(np.maximum(0.,bal).sum())>30_000_000:
        return None
    try:
        ok,x,pot,it=network_ssap(u,v,upper,cost,bal,nodes)
        if not ok or np.shape(x)!=np.shape(upper) or np.shape(pot)!=(nodes,):return None
        if not np.isfinite(x).all() or not np.isfinite(pot).all() or not np.array_equal(x,np.rint(x)):return None
        if np.any(x<0) or np.any(x>upper) or not np.array_equal(A@x,bal):return None
        reduced=cost+pot[u]-pot[v]
        if not np.isfinite(reduced).all() or np.any(reduced[x<upper]<-1.e-7) or np.any(reduced[x>0]>1.e-7):return None
        self._v82_last_solver='network'
        return _v82_result(success=True,x=x,eqlin=_v82_result(marginals=-pot))
    except Exception:
        # Avoid retrying a failed compiler/runtime on every gateway call.
        network_ssap=None
        return None
