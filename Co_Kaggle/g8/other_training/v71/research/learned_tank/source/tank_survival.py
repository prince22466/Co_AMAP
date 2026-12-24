"""NumPy-only exploratory discrete-time next issued-heating-request model.
Probabilities describe the factual training controller policy, not causal heat
need. No cap expansion/control use: seven independent training starts.
"""
import math
import numpy as np
from tank_features import FEATURE_NAMES,HORIZONS
H=np.array(HORIZONS,int);START=np.r_[0,H[:-1]]
PROXY_BIN_ENDS=np.array([6,24,96,288],int)
PROXY_BIN_STARTS=np.r_[0,PROXY_BIN_ENDS[:-1]]
FORMAT='v71-exploratory-issued-heat-survival-v1'

def sigmoid(x):return 1./(1.+np.exp(-np.clip(np.asarray(x,float),-60.,60.)))
def encode_base(F,encoder):
    F=np.asarray(F,float);x=F[...,np.asarray(encoder['indices'],int)]
    med=np.asarray(encoder['median']);scale=np.asarray(encoder['scale'])
    ok=np.isfinite(x);z=np.clip((np.where(ok,x,med)-med)/scale,-8.,8.)
    return np.concatenate([z,(~ok).astype(float)],axis=-1)

def bin_design(F,encoder,ends=H,starts=START):
    F=np.asarray(F,float);assert F.ndim==2 and F.shape[1]==len(FEATURE_NAMES)
    z=encode_base(F,encoder);n=len(F);K=len(ends)
    clock=np.arctan2(F[:,0],F[:,1])%(2*math.pi)
    dow=np.arctan2(F[:,2],F[:,3])%(2*math.pi)
    # Future calendar is deterministic from the public clock, not a future
    # observation. Midpoint shifts represent interval-specific opportunity.
    midpoint=.5*(np.asarray(ends)+np.asarray(starts))
    phase=clock[:,None]+2*math.pi*midpoint[None,:]/288.
    day=dow[:,None]+2*math.pi*np.floor(phase/(2*math.pi))/7.
    b=np.concatenate([np.broadcast_to(z[:,None,:],(n,K,z.shape[1])),np.broadcast_to(np.eye(K)[None,:,:],(n,K,K)),
                      np.broadcast_to(np.log1p(np.asarray(ends)-np.asarray(starts))[None,:,None],(n,K,1)),
                      np.sin(phase)[...,None],np.cos(phase)[...,None],np.sin(day)[...,None],np.cos(day)[...,None]],axis=-1)
    return b.astype(np.float32)
def logits(F,model,ends=H,starts=START):
    d=bin_design(F,model['encoder'],ends,starts)
    return d@np.asarray(model['coef'],float)+float(model['intercept'])
def hazards(F,model,cal=None):
    raw=logits(F,model)
    if cal is not None:raw=float(cal['slope'])*raw+float(cal['intercept'])
    return sigmoid(raw)
def cdf(F,model,cal=None):return 1.-np.cumprod(1.-hazards(F,model,cal),axis=1)
def restricted_wait_bounds(cdf_row):
    c=np.asarray(cdf_row,float);mass=np.diff(np.r_[0.,c]);remaining=1.-float(c[-1])
    low=float(mass@(START+1)+remaining*H[-1]);high=float(mass@H+remaining*H[-1])
    return low/12.,high/12.
def flow_proxy(F,model):
    """Expected cumulative normalized full-valve-equivalent hours (not kWh).
    Piecewise nonnegative quasi-Poisson regression of increment flow-hours.
    """
    raw=logits(F,model,PROXY_BIN_ENDS,PROXY_BIN_STARTS)
    increment=np.exp(np.clip(raw,-25.,20.))
    return np.cumsum(increment,axis=1)
class ExploratoryTankSurvival:
    def __init__(self,artifact):
        self.a=artifact
        if artifact['format']!=FORMAT or tuple(artifact['feature_names'])!=FEATURE_NAMES or tuple(artifact['horizons_ticks'])!=HORIZONS:
            raise ValueError('artifact/feature contract mismatch')
        if artifact.get('qualified_for_control',True):
            raise ValueError('unqualified exploratory artifact cannot authorize tank control')
    def predict(self,f):
        if f is None:return {'prediction_supported':False,'supported':False,'qualified_for_control':False,'reason':'missing_causal_features'}
        f=np.asarray(f,float)[None,:]
        if f.shape!=(1,len(FEATURE_NAMES)):raise ValueError('tank feature width mismatch')
        p=cdf(f,self.a['model'],self.a.get('calibration'))[0]
        all_=[p]+[cdf(f,m)[0] for m in self.a.get('leave_climate_models',[])]
        lo,hi=np.min(all_,axis=0),np.max(all_,axis=0)
        low_wait,high_wait=restricted_wait_bounds(p)
        q=flow_proxy(f,self.a['demand_proxy_model'])[0] if self.a.get('demand_proxy_model') else None
        return dict(prediction_supported=True,supported=False,qualified_for_control=False,reason='sparse_exploratory_only_no_cap_expansion',
                    horizon_ticks=HORIZONS,cdf_issued_heat_request=p,leave_climate_sensitivity_lower=lo,leave_climate_sensitivity_upper=hi,
                    restricted_wait_lower_hours=low_wait,restricted_wait_upper_hours=high_wait,truncated_at_hours=24.,
                    proxy_horizon_ticks=tuple(PROXY_BIN_ENDS),expected_requested_valve_flow_hours=q,
                    use_probability_lower=0.,wait_hours_upper=None,active_gap_steps_upper=None)
