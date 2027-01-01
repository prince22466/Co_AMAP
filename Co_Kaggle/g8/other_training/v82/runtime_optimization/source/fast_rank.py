"""Reject mathematically impossible common-support ranking before expensive interpolation."""
import numpy as np
def fast_rank(self,x,mode,ids,eligible):
    eligible=np.asarray(eligible,bool);ids=np.asarray(ids,dtype=int);mode=np.asarray(mode)
    if eligible.sum()<2:return None
    trust=(self.eval_n[:,ids]>=self.EVAL_MIN)&(self.err_local[:,ids]<self.err_native[:,ids])
    trusted=(mode>=0)&trust[np.clip(mode,0,1),np.arange(len(ids))[None,:]]
    potential=np.all(trusted[eligible],axis=0)
    if not potential.any():return None
    # Room-wise kernel calculations are independent. Omit only rooms
    # that cannot pass the original common-support condition.
    d,ok=self.interpolate(np.asarray(x)[:,potential],mode[:,potential],ids[potential])
    common=np.all(ok[eligible],axis=0)
    if not common.any():return None
    d[:,~common]=0.;d[~eligible]=0.
    if not np.isfinite(d).all() or not np.any(d):return None
    result=np.zeros(mode.shape,float);result[:,potential]=d
    return result
